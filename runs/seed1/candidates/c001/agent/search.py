"""Tree search over candidate solutions: draft / debug / improve with a greedy policy.

Changes vs c000:
- Compact history (one short line per past attempt + full code only for current best).
- Re-run top candidates to average out noise; select by mean public score.
- Extract PUBLIC_SCORE directly from stdout; reviewer is only a fallback.
- More initial drafts; lower debug probability.
"""

import json
import random
import re
from pathlib import Path

from client import llm, BudgetExhausted, status
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review

NUM_DRAFTS = 4
DEBUG_PROB = 0.35
MAX_DEBUG_DEPTH = 2
RERUN_TOP_K = 3
SCORE_RE = re.compile(r"PUBLIC_SCORE:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_score(output: str):
    matches = SCORE_RE.findall(output)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        # extra executions of already-created nodes, keyed by node id -> list of metrics
        self.reruns: dict[str, list[float]] = {}

    # --- compact history: one line per attempt, plus the best solution's code ---
    def history(self, include_best_code: bool = True) -> str:
        if not self.nodes:
            return "(none yet)"
        lines = []
        for n in self.nodes:
            tag = "BUG" if n["is_bug"] else f"metric={n['metric']:.4f}" if isinstance(n["metric"], (int, float)) else "metric=?"
            plan = (n["plan"] or "").replace("\n", " ")[:220]
            summ = (n["summary"] or "").replace("\n", " ")[:220]
            lines.append(f"- {n['id']} ({n['op']}): {tag}. plan: {plan} | review: {summ}")
        hist = "\n".join(lines)
        if include_best_code:
            best = self.best_node()
            if best is not None:
                hist += (f"\n\nBest so far ({best['id']}, metric={best['metric']}):\n"
                         f"```python\n{best['code']}\n```")
        return hist

    def best_node(self):
        good = [n for n in self.nodes if not n["is_bug"] and isinstance(n["metric"], (int, float))]
        if not good:
            return None
        return max(good, key=lambda n: self.mean_metric(n))

    def mean_metric(self, n: dict) -> float:
        vals = [n["metric"]] + self.reruns.get(n["id"], [])
        vals = [v for v in vals if isinstance(v, (int, float))]
        return sum(vals) / len(vals) if vals else float("-inf")

    # --- search policy (greedy) ---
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
        # 20% chance to explore a fresh draft to maintain diversity
        if random.random() < 0.2 and len(drafts) < NUM_DRAFTS + 2:
            return "draft", None
        return "improve", max(good, key=lambda n: self.mean_metric(n))

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history(include_best_code=True))
        elif op == "improve":
            prompt = improve_prompt(self.task_md, parent, self.history(include_best_code=False))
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
        # Try to parse PUBLIC_SCORE directly first.
        direct = parse_score(res["stdout"])
        if direct is not None and res.get("exit_code") == 0 and not res.get("timed_out"):
            metric = direct
            is_bug = False
            summary = f"public score parsed directly: {metric}"
        else:
            verdict = review(self.task_md, code or "", output)
            metric = verdict["metric"]
            is_bug = verdict["is_bug"]
            summary = verdict["summary"]
        node = {"id": nid, "op": op, "parent": parent["id"] if parent else None, "plan": plan,
                "code": code or "", "output": output, "is_bug": is_bug,
                "metric": metric, "summary": summary, "children": [],
                "debug_depth": (parent["debug_depth"] + 1) if op == "debug" else 0,
                "prompt_chars": len(prompt)}
        if parent:
            parent["children"].append(nid)
        self.nodes.append(node)
        with Path("/work/trace.jsonl").open("a") as f:
            f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug", "metric",
                                                     "summary", "prompt_chars")}) + "\n")
        return node

    def run(self) -> None:
        while True:
            self.step()

    # --- noise-reduction: re-execute top candidates to average their metric ---
    def reduce_noise(self) -> None:
        good = [n for n in self.nodes if not n["is_bug"] and isinstance(n["metric"], (int, float)) and n["code"]]
        if not good:
            return
        good.sort(key=lambda n: n["metric"], reverse=True)
        top = good[:RERUN_TOP_K]
        for n in top:
            try:
                remaining = status().get("remaining", 0.0) if callable(status) else 0.0
            except Exception:
                remaining = 0.0
            if remaining < 0.005:
                return
            try:
                res = execute(n["code"], node_id=n["id"] + "_r")
            except Exception:
                return
            if res.get("exit_code") != 0 or res.get("timed_out"):
                continue
            m = parse_score(res["stdout"])
            if m is None:
                continue
            self.reruns.setdefault(n["id"], []).append(m)

    # --- final selection: best averaged public metric; ties -> best single run ---
    def select_final(self) -> dict:
        try:
            self.reduce_noise()
        except BudgetExhausted:
            pass
        except Exception:
            pass
        good = [n for n in self.nodes if not n["is_bug"] and isinstance(n["metric"], (int, float)) and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        return max(good, key=lambda n: (self.mean_metric(n), n["metric"]))
