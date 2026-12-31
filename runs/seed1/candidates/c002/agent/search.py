"""Tree search over candidate solutions: draft / debug / improve with a greedy policy.

Changes vs c001:
- Inline noise reduction: when a new node matches/beats the current best metric, re-execute it
  immediately once (if budget allows) to confirm the score. This is far more budget-efficient
  than end-of-run reruns, which rarely fit in the remaining budget.
- Smarter improve prompts: include a short summary of sibling attempts (other improves from the
  same parent) with their metric deltas, so the model doesn't propose variations already tried.
- If the current best has accumulated many failing improve children, occasionally pick the 2nd
  best as the parent to escape local plateaus.
- Final selection prefers the node with the highest mean metric; ties broken by number of
  confirmed runs (more = more reliable), then by max single score.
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
CONFIRM_THRESHOLD = 0.995  # fraction of current best to trigger a confirm rerun
MIN_REMAINING_FOR_RERUN = 0.004
SCORE_RE = re.compile(r"PUBLIC_SCORE:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_score(output: str):
    matches = SCORE_RE.findall(output)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def remaining_dollars() -> float:
    try:
        s = status() if callable(status) else {}
        return float(s.get("remaining", 0.0))
    except Exception:
        return 0.0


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
            tag = "BUG" if n["is_bug"] else f"metric={self.mean_metric(n):.4f}" if isinstance(n["metric"], (int, float)) else "metric=?"
            plan = (n["plan"] or "").replace("\n", " ")[:220]
            summ = (n["summary"] or "").replace("\n", " ")[:200]
            lines.append(f"- {n['id']} ({n['op']}): {tag}. plan: {plan} | review: {summ}")
        hist = "\n".join(lines)
        if include_best_code:
            best = self.best_node()
            if best is not None:
                hist += (f"\n\nBest so far ({best['id']}, metric={best['metric']}):\n"
                         f"```python\n{best['code']}\n```")
        return hist

    def sibling_summary(self, parent_id: str) -> str:
        """Compact summary of attempts that improved from the same parent, so the
        model can see what has already been tried and the direction of effect."""
        sibs = [n for n in self.nodes if n.get("parent") == parent_id and n["op"] == "improve"]
        if not sibs:
            return "(no previous improvement attempts from this parent)"
        parent = next((n for n in self.nodes if n["id"] == parent_id), None)
        base = self.mean_metric(parent) if parent else float("nan")
        lines = []
        for n in sibs:
            if n["is_bug"]:
                tag = "BUG"
            elif isinstance(n["metric"], (int, float)):
                m = self.mean_metric(n)
                delta = m - base if isinstance(base, (int, float)) else 0.0
                tag = f"metric={m:.4f} (Δ={delta:+.4f})"
            else:
                tag = "metric=?"
            plan = (n["plan"] or "").replace("\n", " ")[:300]
            lines.append(f"- {n['id']}: {tag}. idea: {plan}")
        return "\n".join(lines)

    def best_node(self):
        good = [n for n in self.nodes if not n["is_bug"] and isinstance(n["metric"], (int, float))]
        if not good:
            return None
        return max(good, key=lambda n: (self.mean_metric(n), self.num_runs(n)))

    def num_runs(self, n: dict) -> int:
        return 1 + len(self.reruns.get(n["id"], []))

    def mean_metric(self, n: dict) -> float:
        if n["is_bug"] or not isinstance(n["metric"], (int, float)):
            return float("-inf")
        vals = [n["metric"]] + self.reruns.get(n["id"], [])
        vals = [v for v in vals if isinstance(v, (int, float))]
        return sum(vals) / len(vals) if vals else float("-inf")

    # --- search policy (greedy with a small escape mechanism) ---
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
        # 15% chance to explore a fresh draft to maintain diversity
        if random.random() < 0.15 and len(drafts) < NUM_DRAFTS + 3:
            return "draft", None
        good_sorted = sorted(good, key=lambda n: self.mean_metric(n), reverse=True)
        best = good_sorted[0]
        # Count non-improving children: if the best has many failed improves, 25% chance
        # to pick the 2nd best instead to escape the plateau.
        best_mean = self.mean_metric(best)
        failing = 0
        for n in self.nodes:
            if n.get("parent") == best["id"] and n["op"] == "improve":
                if n["is_bug"] or self.mean_metric(n) <= best_mean:
                    failing += 1
        if failing >= 5 and len(good_sorted) >= 2 and random.random() < 0.25:
            return "improve", good_sorted[1]
        return "improve", best

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history(include_best_code=True))
        elif op == "improve":
            sib = self.sibling_summary(parent["id"])
            prompt = improve_prompt(self.task_md, parent,
                                    self.history(include_best_code=False), sibling_summary=sib)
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
        # Inline confirmation rerun: if this is a (new) best-looking node, verify once.
        self.maybe_confirm(node)
        return node

    def maybe_confirm(self, node: dict) -> None:
        """If `node` claims a score at least as good as the current best (excluding itself),
        re-execute it once to average out noise. Skip if budget is low or if we already
        reran it."""
        if node["is_bug"] or not isinstance(node["metric"], (int, float)) or not node["code"]:
            return
        if node["id"] in self.reruns:
            return
        # Find the current top (among confirmed candidates), ignoring the new node.
        others = [n for n in self.nodes if n["id"] != node["id"] and not n["is_bug"]
                  and isinstance(n["metric"], (int, float))]
        if not others:
            return
        top = max(self.mean_metric(n) for n in others)
        if top <= 0:
            return
        if node["metric"] < CONFIRM_THRESHOLD * top:
            return
        if remaining_dollars() < MIN_REMAINING_FOR_RERUN:
            return
        try:
            res = execute(node["code"], node_id=node["id"] + "_c")
        except BudgetExhausted:
            return
        except Exception:
            return
        if res.get("exit_code") != 0 or res.get("timed_out"):
            return
        m = parse_score(res["stdout"])
        if m is None:
            return
        self.reruns.setdefault(node["id"], []).append(m)

    def run(self) -> None:
        while True:
            self.step()

    # --- noise-reduction: re-execute top candidates to average their metric ---
    def reduce_noise(self) -> None:
        good = [n for n in self.nodes if not n["is_bug"] and isinstance(n["metric"], (int, float)) and n["code"]]
        if not good:
            return
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        top = good[:RERUN_TOP_K]
        for n in top:
            if remaining_dollars() < MIN_REMAINING_FOR_RERUN:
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

    # --- final selection: best averaged public metric; prefer more-confirmed candidates ---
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
        return max(good, key=lambda n: (self.mean_metric(n), self.num_runs(n), n["metric"]))
