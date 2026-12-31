"""Tree search over candidate solutions: draft / debug / improve, with end-of-run re-evaluation."""

import json
import math
import random
from pathlib import Path

from client import llm, status
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review

NUM_DRAFTS = 4
DEBUG_PROB = 0.5
MAX_DEBUG_DEPTH = 3
REEVAL_TOP = 3        # number of top distinct candidates to re-evaluate at the end
REEVAL_RUNS = 3       # extra runs per top candidate
REEVAL_RESERVE_FRAC = 0.12  # fraction of total budget reserved for re-eval phase
IMPROVE_TOPK = 3      # sample improve parent among top-K distinct good nodes
IMPROVE_TEMP = 0.03   # softmax temperature over metric (lower -> greedier)
STAGNATION_PENALTY = 0.015  # subtract per stagnated child in softmax logit


def _parse_public_score(output: str):
    for line in output.splitlines()[::-1]:
        line = line.strip()
        if line.startswith("PUBLIC_SCORE:"):
            try:
                return float(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        self._reeval_done = False
        self._total_budget = None  # inferred from first status() call

    # --- history construction ---
    def _best_distinct(self, limit: int = 2):
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        seen = {}
        for n in sorted(good, key=lambda x: x["metric"], reverse=True):
            seen.setdefault(n["code"], n)
        return list(seen.values())[:limit]

    def history(self, include_full_ids=None) -> str:
        """Compact history: plan + metric + short summary for every node; full code only for
        the nodes in include_full_ids (plus the top-2 distinct good solutions)."""
        include_full = set(include_full_ids or [])
        for n in self._best_distinct(2):
            include_full.add(n["id"])
        parts = []
        for n in self.nodes:
            result = "BUG" if n["is_bug"] else f"metric={n['metric']}"
            head = f"## Attempt {n['id']} ({n['op']}, parent={n['parent']})\nResult: {result}\n"
            head += f"Plan: {n['plan'][:600]}\n"
            if n["summary"]:
                head += f"Summary: {n['summary'][:300]}\n"
            if n["id"] in include_full and n["code"]:
                head += f"Code:\n```python\n{n['code']}\n```\n"
                tail = n["output"][-1500:] if n["is_bug"] else n["output"][-500:]
                if tail:
                    head += f"Output tail:\n{tail}\n"
            parts.append(head)
        return "\n".join(parts) if parts else "(none yet)"

    # --- search policy: softmax among top-K good parents, with stagnation penalty ---
    def _pick_improve_parent(self):
        good = self._best_distinct(IMPROVE_TOPK)
        if not good:
            return None
        logits = []
        for n in good:
            # Count consecutive non-improving children (relative to this parent's metric).
            stagn = 0
            for cid in n["children"]:
                c = next((x for x in self.nodes if x["id"] == cid), None)
                if c is None: continue
                if c["is_bug"] or c["metric"] is None or c["metric"] <= n["metric"]:
                    stagn += 1
            logits.append(n["metric"] / max(IMPROVE_TEMP, 1e-6) - STAGNATION_PENALTY * stagn / max(IMPROVE_TEMP, 1e-6))
        m = max(logits)
        weights = [math.exp(l - m) for l in logits]
        s = sum(weights)
        weights = [w / s for w in weights]
        r = random.random()
        acc = 0.0
        for n, w in zip(good, weights):
            acc += w
            if r <= acc:
                return n
        return good[-1]

    def choose(self):
        drafts = [n for n in self.nodes if n["op"] == "draft"]
        if len(drafts) < NUM_DRAFTS:
            return "draft", None
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None]
        buggy_leaves = [n for n in self.nodes if n["is_bug"] and not n["children"]
                        and n["debug_depth"] < MAX_DEBUG_DEPTH]
        if buggy_leaves and random.random() < DEBUG_PROB:
            return "debug", random.choice(buggy_leaves)
        if not good:
            return "draft", None
        parent = self._pick_improve_parent()
        if parent is None:
            return "draft", None
        return "improve", parent

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history())
        elif op == "improve":
            prompt = improve_prompt(self.task_md, parent, self.history([parent["id"]]))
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
        output = (res["stdout"] + "\n" + res["stderr"]).strip()
        verdict = review(self.task_md, code or "", output)
        node = {"id": nid, "op": op, "parent": parent["id"] if parent else None, "plan": plan,
                "code": code or "", "output": output, "is_bug": verdict["is_bug"],
                "metric": verdict["metric"], "summary": verdict["summary"], "children": [],
                "debug_depth": (parent["debug_depth"] + 1) if op == "debug" else 0,
                "metrics": [verdict["metric"]] if verdict["metric"] is not None else [],
                "prompt_chars": len(prompt)}
        if parent:
            parent["children"].append(nid)
        self.nodes.append(node)
        with Path("/work/trace.jsonl").open("a") as f:
            f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug", "metric",
                                                     "summary", "prompt_chars")}) + "\n")
        return node

    def _remaining(self):
        try:
            st = status()
        except Exception:
            return None
        rem = st.get("remaining")
        spent = st.get("spent")
        if rem is not None and spent is not None and self._total_budget is None:
            self._total_budget = rem + spent
        return rem

    def run(self) -> None:
        while True:
            if not self._reeval_done:
                rem = self._remaining()
                if rem is not None and self._total_budget is not None:
                    thresh = max(0.015, REEVAL_RESERVE_FRAC * self._total_budget)
                    if rem <= thresh:
                        self._reevaluate_top()
                        self._reeval_done = True
            self.step()

    # --- re-evaluate top candidates to average out noise ---
    def _reevaluate_top(self) -> None:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return
        seen = {}
        for n in sorted(good, key=lambda x: x["metric"], reverse=True):
            seen.setdefault(n["code"], n)
        uniq = list(seen.values())
        top = sorted(uniq, key=lambda n: n["metric"], reverse=True)[:REEVAL_TOP]
        # Interleave: run one extra evaluation for each top candidate in round-robin.
        for r in range(REEVAL_RUNS):
            for n in top:
                rem = self._remaining()
                if rem is not None and rem <= 0.002:
                    return
                rid = f"{n['id']}_re{len(n['metrics'])}"
                try:
                    res = execute(n["code"], node_id=rid)
                except Exception:
                    return
                out = (res["stdout"] + "\n" + res["stderr"]).strip()
                m = _parse_public_score(out)
                if m is not None:
                    n["metrics"].append(m)

    # --- final selection: best mean metric; prefer more-evaluated on near ties ---
    def select_final(self) -> dict:
        # Last-chance re-eval if we never entered the reserved phase.
        if not self._reeval_done:
            try:
                self._reevaluate_top()
                self._reeval_done = True
            except Exception:
                pass
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}

        def mean(n):
            ms = n.get("metrics") or [n["metric"]]
            return sum(ms) / len(ms)

        def key(n):
            # Primary: mean metric. Secondary: evaluation count (robustness).
            return (mean(n), len(n.get("metrics") or [n["metric"]]))

        best = max(good, key=key)
        best = dict(best)
        ms = best.get("metrics") or [best["metric"]]
        best["metric"] = sum(ms) / len(ms)
        return best
