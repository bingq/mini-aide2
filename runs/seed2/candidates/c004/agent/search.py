"""Tree search over candidate solutions with exploration, plateau escape, and robust selection."""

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
EXPLORE_PROB = 0.15   # pick a non-best good node for improve (lowered: tight exploitation wins)
PLATEAU_WINDOW = 5    # consecutive non-improving improves of best before forcing a draft (raised)
MAX_EXTRA_DRAFTS = 2  # cap on plateau-triggered new drafts (lowered)

# Final-selection robustness: a candidate within this *relative* gap of the best is treated as tied.
SEL_REL_EPS = 0.01    # 1% of best metric
SEL_ABS_EPS = 1e-6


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
            lo = min(x["metric"] for x in others)
            weights = [max(1e-6, n["metric"] - lo + 1e-3) for n in others]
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
                "prompt_chars": len(prompt)}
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

    # --- final selection: robust against noisy public metric ---
    def select_final(self) -> dict:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        good.sort(key=lambda n: n["metric"], reverse=True)
        top_metric = good[0]["metric"]
        # candidates within relative/absolute epsilon of the best
        gap = max(SEL_ABS_EPS, abs(top_metric) * SEL_REL_EPS)
        tied = [n for n in good if top_metric - n["metric"] <= gap]
        if len(tied) == 1:
            return tied[0]
        # For each tied candidate, compute a confirmation score: how many OTHER good nodes
        # are within the same gap of top_metric and share lineage (parent, child, or sibling via parent).
        # Prefer the candidate whose lineage was independently reproduced near the top.
        ids = {n["id"]: n for n in self.nodes}
        near_top_ids = {n["id"] for n in tied}

        def lineage_set(n):
            s = {n["id"]}
            if n["parent"]:
                s.add(n["parent"])
                # siblings
                parent = ids.get(n["parent"])
                if parent:
                    for cid in parent.get("children", []):
                        s.add(cid)
            for cid in n.get("children", []):
                s.add(cid)
            return s

        def score(n):
            lin = lineage_set(n)
            confirm = len(lin & near_top_ids)
            # tiebreakers: more confirmation, then higher metric, then later node (more mature)
            return (confirm, n["metric"], int(n["id"][1:]))

        return max(tied, key=score)
