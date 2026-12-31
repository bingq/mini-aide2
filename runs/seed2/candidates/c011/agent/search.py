"""Tree search over candidate solutions with exploration, plateau escape, confirmation re-runs."""

import json
import random
from pathlib import Path

from client import llm, BudgetExhausted, status
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review, parse_public_score

NUM_INITIAL_DRAFTS = 3
DEBUG_PROB = 0.5
MAX_DEBUG_DEPTH = 3
EXPLORE_PROB = 0.25
PLATEAU_WINDOW = 3
MAX_EXTRA_DRAFTS = 3

# Confirmation: re-run the top-K candidates to reduce selection variance.
CONFIRM_TOP_K = 2
CONFIRM_GAP = 0.03
CONFIRM_MIN_REMAINING = 0.01

# History pruning: keep prompts from growing unboundedly late in a run.
HISTORY_MAX = 14
# Tie-breaking window for noisy-task final selection.
TIE_WINDOW = 0.03


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        self.extra_drafts = 0

    # --- compact history with pruning ---
    def history(self, exclude_id: str | None = None, parent_id: str | None = None) -> str:
        if not self.nodes:
            return "(none yet)"
        # Always keep: current parent, the global best, parent's siblings (recent ones),
        # and most recent nodes. Drop buggy nodes whose child debug succeeded.
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None]
        best_id = max(good, key=lambda n: n["metric"])["id"] if good else None
        # Buggy nodes already resolved by a successful debug child: deprioritize.
        resolved_bugs = set()
        for n in self.nodes:
            if n["op"] == "debug" and not n["is_bug"] and n["metric"] is not None and n["parent"]:
                resolved_bugs.add(n["parent"])

        keep: list[dict] = []
        kept_ids: set[str] = set()

        def _add(n):
            if n["id"] in kept_ids or n["id"] == exclude_id:
                return
            keep.append(n)
            kept_ids.add(n["id"])

        # Priority 1: best node.
        if best_id:
            for n in self.nodes:
                if n["id"] == best_id:
                    _add(n); break
        # Priority 2: current parent.
        if parent_id:
            for n in self.nodes:
                if n["id"] == parent_id:
                    _add(n); break
        # Priority 3: fill with most recent nodes, skipping resolved bugs first.
        for n in reversed(self.nodes):
            if len(keep) >= HISTORY_MAX:
                break
            if n["id"] in resolved_bugs:
                continue
            _add(n)
        # If still room, add resolved bugs (oldest first, they carry little info).
        if len(keep) < HISTORY_MAX:
            for n in self.nodes:
                if len(keep) >= HISTORY_MAX:
                    break
                if n["id"] in resolved_bugs:
                    _add(n)

        # Render in original chronological order for readability.
        keep.sort(key=lambda n: n["id"])
        lines = []
        for n in keep:
            m = "BUG" if n["is_bug"] else f"metric={n['metric']}"
            plan = n["plan"].replace("\n", " ")[:220]
            lines.append(f"- {n['id']} ({n['op']}, {m}): {plan}")
        if len(self.nodes) - (1 if exclude_id else 0) > len(keep):
            lines.insert(0, f"(showing {len(keep)} of {len(self.nodes)} attempts; older/resolved omitted)")
        return "\n".join(lines) if lines else "(none yet)"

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
        pid = parent["id"] if parent else None
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history(parent_id=None))
        elif op == "improve":
            prompt = improve_prompt(self.task_md, parent, self.history(exclude_id=pid, parent_id=pid))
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
        node = {"id": nid, "op": op, "parent": pid, "plan": plan,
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

    # --- confirmation re-runs on top-K candidates ---
    def _confirm_top(self, good: list[dict]) -> None:
        try:
            rem = status().get("remaining", 0.0) if callable(status) else 0.0
        except Exception:
            rem = 0.0
        if rem < CONFIRM_MIN_REMAINING:
            return
        good_sorted = sorted(good, key=lambda n: n["metric"], reverse=True)
        topk = good_sorted[:CONFIRM_TOP_K]
        if len(topk) < 2:
            return
        if topk[0]["metric"] - topk[1]["metric"] > CONFIRM_GAP:
            return
        for n in topk:
            try:
                res = execute(n["code"], node_id=n["id"] + "_c")
            except Exception:
                continue
            out = (res.get("stdout", "") + "\n" + res.get("stderr", "")).strip()
            s = parse_public_score(out)
            if s is not None and res.get("exit_code", 0) == 0 and not res.get("timed_out", False):
                n["scores"].append(s)
            try:
                if status().get("remaining", 0.0) < CONFIRM_MIN_REMAINING:
                    break
            except Exception:
                break
        for n in topk:
            if n["scores"]:
                mean = sum(n["scores"]) / len(n["scores"])
                original = n["scores"][0]
                n["metric"] = max(original, mean)

    # --- final selection: robust lineage-based tie-break ---
    def _lineage_mean(self, node: dict, good_by_id: dict) -> float:
        """Mean metric of node, its parent, and its direct children (those in good_by_id)."""
        vals = [node["metric"]]
        if node["parent"] and node["parent"] in good_by_id:
            vals.append(good_by_id[node["parent"]]["metric"])
        for cid in node.get("children", []):
            if cid in good_by_id:
                vals.append(good_by_id[cid]["metric"])
        return sum(vals) / len(vals)

    def select_final(self) -> dict:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        try:
            self._confirm_top(good)
        except Exception:
            pass
        good.sort(key=lambda n: n["metric"], reverse=True)
        top_metric = good[0]["metric"]
        # Robust tie-break: all candidates within TIE_WINDOW of the top become contenders.
        contenders = [n for n in good if top_metric - n["metric"] <= TIE_WINDOW + 1e-9]
        if len(contenders) == 1:
            return contenders[0]
        good_by_id = {n["id"]: n for n in good}
        def rank_key(n):
            lm = self._lineage_mean(n, good_by_id)
            n_scores = len(n.get("scores", []))
            # Prefer: more confirmation scores, then higher lineage mean, then higher metric,
            # then earlier id (more stable/older code gets a slight edge).
            return (n_scores, lm, n["metric"], -int(n["id"][1:]))
        return max(contenders, key=rank_key)
