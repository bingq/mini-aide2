"""Tree search over candidate solutions with exploration, plateau escape, confirmation re-runs."""

import json
import random
from pathlib import Path

from client import llm, BudgetExhausted, status
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review, parse_public_score

NUM_INITIAL_DRAFTS = 2
DEBUG_PROB = 0.5
MAX_DEBUG_DEPTH = 3
EXPLORE_PROB = 0.25
PLATEAU_WINDOW = 3
MAX_EXTRA_DRAFTS = 4

# Confirmation: at the end re-run the top-K candidates multiple times to reduce
# selection variance on noisy public evaluators (e.g. oracleqa). Each re-run
# costs only execution seconds (no LLM call), so this is a cheap way to improve
# final selection. We keep the top-K small (2) and the gap tight so we don't
# waste budget when one candidate is clearly ahead.
CONFIRM_TOP_K = 2
CONFIRM_GAP = 0.08         # only confirm when top candidates are within this raw-score gap
CONFIRM_REPS = 2           # extra reruns per top candidate
CONFIRM_MIN_REMAINING = 0.01  # dollars; skip confirmation below this remaining


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        self.extra_drafts = 0

    # --- compact history ---
    def history(self, exclude_id: str | None = None) -> str:
        if not self.nodes:
            return "(none yet)"
        lines = []
        for n in self.nodes:
            if n["id"] == exclude_id:
                continue
            m = "BUG" if n["is_bug"] else f"metric={n['metric']}"
            plan = n["plan"].replace("\n", " ")[:240]
            lines.append(f"- {n['id']} ({n['op']}, {m}): {plan}")
        return "\n".join(lines)

    # --- search policy ---
    def _best(self):
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None]
        return max(good, key=lambda n: n["metric"]) if good else None

    def _non_improving_streak(self, best) -> int:
        count = 0
        for n in reversed(self.nodes):
            if n["id"] == best["id"]:
                break
            if n["is_bug"] or n["metric"] is None:
                count += 1
                continue
            if n["metric"] < best["metric"] - 1e-12:
                count += 1
            else:
                break
        return count

    def choose(self):
        drafts = [n for n in self.nodes if n["op"] == "draft"]
        if len(drafts) < NUM_INITIAL_DRAFTS:
            return "draft", None
        buggy_leaves = [n for n in self.nodes if n["is_bug"] and not n["children"]
                        and n["debug_depth"] < MAX_DEBUG_DEPTH]
        if buggy_leaves and random.random() < DEBUG_PROB:
            return "debug", random.choice(buggy_leaves)
        best = self._best()
        if best is None:
            return "draft", None
        if self.extra_drafts < MAX_EXTRA_DRAFTS and self._non_improving_streak(best) >= PLATEAU_WINDOW:
            self.extra_drafts += 1
            return "draft", None
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None]
        if len(good) >= 2 and random.random() < EXPLORE_PROB:
            others = [n for n in good if n["id"] != best["id"]]
            weights = [max(1e-6, n["metric"] - min(x["metric"] for x in others) + 1e-3) for n in others]
            pick = random.choices(others, weights=weights, k=1)[0]
            return "improve", pick
        return "improve", best

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history())
        elif op == "improve":
            prompt = improve_prompt(self.task_md, parent, self.history(exclude_id=parent["id"]))
        else:
            prompt = debug_prompt(self.task_md, parent)
        reply = llm([{"role": "user", "content": prompt}], purpose=op)
        plan, code = extract_code(reply)
        nid = f"n{len(self.nodes):03d}"
        if not code:
            res = {"stdout": "", "stderr": "no python code block in the reply", "exit_code": 1,
                   "timed_out": False}
        else:
            res = execute(code, node_id=nid)
        output = (res.get("stdout", "") + "\n" + res.get("stderr", "")).strip()
        verdict = review(self.task_md, code or "", output,
                         exit_code=res.get("exit_code", 0),
                         timed_out=res.get("timed_out", False))
        node = {"id": nid, "op": op, "parent": parent["id"] if parent else None, "plan": plan,
                "code": code or "", "output": output, "is_bug": verdict["is_bug"],
                "metric": verdict["metric"], "summary": verdict["summary"], "children": [],
                "debug_depth": (parent["debug_depth"] + 1) if op == "debug" else 0,
                "prompt_chars": len(prompt),
                "scores": [verdict["metric"]] if verdict["metric"] is not None else []}
        if parent:
            parent["children"].append(nid)
        self.nodes.append(node)
        try:
            with Path("/work/trace.jsonl").open("a") as f:
                f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug", "metric",
                                                         "summary", "prompt_chars")}) + "\n")
        except Exception:
            pass
        return node

    def run(self) -> None:
        while True:
            self.step()

    def _remaining(self) -> float:
        try:
            return float(status().get("remaining", 0.0))
        except Exception:
            return 0.0

    # --- confirmation re-runs on top-K candidates to pick a more robust winner ---
    def _confirm_top(self, good: list[dict]) -> None:
        if self._remaining() < CONFIRM_MIN_REMAINING:
            return
        good_sorted = sorted(good, key=lambda n: n["metric"], reverse=True)
        topk = good_sorted[:CONFIRM_TOP_K]
        if len(topk) < 2:
            return
        # Only confirm when the top-2 are close (otherwise we trust the leader).
        if topk[0]["metric"] - topk[1]["metric"] > CONFIRM_GAP:
            return
        # Interleave reruns across candidates so that if we run out of budget
        # mid-way, both candidates have gotten roughly equal confirmation.
        for _ in range(CONFIRM_REPS):
            for n in topk:
                if self._remaining() < CONFIRM_MIN_REMAINING:
                    break
                try:
                    res = execute(n["code"], node_id=n["id"] + f"_c{len(n['scores'])}")
                except Exception:
                    continue
                out = (res.get("stdout", "") + "\n" + res.get("stderr", "")).strip()
                s = parse_public_score(out)
                if s is not None and res.get("exit_code", 0) == 0 and not res.get("timed_out", False):
                    n["scores"].append(s)
            else:
                continue
            break
        for n in topk:
            if n["scores"]:
                n["metric"] = sum(n["scores"]) / len(n["scores"])

    # --- final selection ---
    def select_final(self) -> dict:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        # Try confirmation re-runs; swallow all errors (final.py must always be written).
        try:
            self._confirm_top(good)
        except Exception:
            pass
        good.sort(key=lambda n: n["metric"], reverse=True)
        top = good[0]
        eps = 1e-9
        tied = [n for n in good if abs(n["metric"] - top["metric"]) <= eps]
        if len(tied) > 1:
            def chain_score(n):
                pid = n["parent"]
                siblings = [x for x in good if x["parent"] == pid]
                # Prefer more confirmed (more scores), then more siblings, then earlier id.
                return (len(n.get("scores", [])), len(siblings), -int(n["id"][1:]))
            top = max(tied, key=chain_score)
        return top
