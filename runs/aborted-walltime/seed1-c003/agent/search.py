"""Tree search over candidate solutions: draft / debug / improve with a greedy policy.

Changes vs c001:
- Reserve budget at the end for reruns of top candidates (stop main loop early based on an
  EMA of per-step cost).
- In select_final, rerun top-K multiple times to average out public-metric noise before
  committing to a final choice.
- Select final by mean metric, tie-broken by min (pessimistic) to avoid lucky outliers.
- When improving on a parent that timed out, include a short timeout warning.
"""

import json
import random
import re
import time
from pathlib import Path

from client import llm, BudgetExhausted, status
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review

NUM_DRAFTS = 4
DEBUG_PROB = 0.35
MAX_DEBUG_DEPTH = 2
RERUN_TOP_K = 3
MAX_RERUNS_PER_NODE = 3
SCORE_RE = re.compile(r"PUBLIC_SCORE:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_score(output: str):
    matches = SCORE_RE.findall(output)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _remaining() -> float:
    try:
        s = status() if callable(status) else {}
        return float(s.get("remaining", 0.0))
    except Exception:
        return 0.0


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        self.reruns: dict[str, list[float]] = {}
        self.step_cost_ema: float = 0.0  # exponential moving average of per-step cost
        self.last_remaining: float | None = None

    # --- compact history: one line per attempt, plus the best solution's code ---
    def history(self, include_best_code: bool = True) -> str:
        if not self.nodes:
            return "(none yet)"
        lines = []
        for n in self.nodes:
            if n["is_bug"]:
                tag = "TIMEOUT" if n.get("timed_out") else "BUG"
            elif isinstance(n["metric"], (int, float)):
                tag = f"metric={self.mean_metric(n):.4f}"
            else:
                tag = "metric=?"
            plan = (n["plan"] or "").replace("\n", " ")[:220]
            summ = (n["summary"] or "").replace("\n", " ")[:220]
            lines.append(f"- {n['id']} ({n['op']}): {tag}. plan: {plan} | review: {summ}")
        hist = "\n".join(lines)
        if include_best_code:
            best = self.best_node()
            if best is not None:
                hist += (f"\n\nBest so far ({best['id']}, metric={self.mean_metric(best):.4f}):\n"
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

    def min_metric(self, n: dict) -> float:
        vals = [n["metric"]] + self.reruns.get(n["id"], [])
        vals = [v for v in vals if isinstance(v, (int, float))]
        return min(vals) if vals else float("-inf")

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
        if random.random() < 0.2 and len(drafts) < NUM_DRAFTS + 2:
            return "draft", None
        return "improve", max(good, key=lambda n: self.mean_metric(n))

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history(include_best_code=True))
        elif op == "improve":
            extra = ""
            if parent and parent.get("timed_out"):
                extra = " The parent timed out — prioritize making the solution faster."
            prompt = improve_prompt(self.task_md, parent, self.history(include_best_code=False))
            if extra:
                prompt = prompt + "\n\nNote:" + extra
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
        timed_out = bool(res.get("timed_out"))
        direct = parse_score(res["stdout"])
        if direct is not None and res.get("exit_code") == 0 and not timed_out:
            metric = direct
            is_bug = False
            summary = f"public score parsed directly: {metric}"
        else:
            verdict = review(self.task_md, code or "", output)
            metric = verdict["metric"]
            is_bug = verdict["is_bug"]
            summary = verdict["summary"]
            if timed_out and not summary:
                summary = "execution timed out"
        node = {"id": nid, "op": op, "parent": parent["id"] if parent else None, "plan": plan,
                "code": code or "", "output": output, "is_bug": is_bug,
                "metric": metric, "summary": summary, "children": [],
                "timed_out": timed_out,
                "debug_depth": (parent["debug_depth"] + 1) if op == "debug" else 0,
                "prompt_chars": len(prompt)}
        if parent:
            parent["children"].append(nid)
        self.nodes.append(node)
        with Path("/work/trace.jsonl").open("a") as f:
            f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug", "metric",
                                                     "summary", "prompt_chars")}) + "\n")
        return node

    # --- main loop with budget reservation for end-stage reruns ---
    def run(self) -> None:
        while True:
            remaining_before = _remaining()
            # If we have enough nodes and little budget, stop to reserve for reruns.
            # Reserve enough for ~2-3 reruns of top candidates.
            good = [n for n in self.nodes if not n["is_bug"]
                    and isinstance(n["metric"], (int, float))]
            if len(good) >= 3 and self.step_cost_ema > 0:
                # Reserve ~2x step cost for reruns (reruns are mostly execution + no LLM).
                reserve = max(0.01, 1.5 * self.step_cost_ema)
                if remaining_before < reserve:
                    return
            self.step()
            remaining_after = _remaining()
            if self.last_remaining is not None:
                spent_this_step = max(0.0, self.last_remaining - remaining_after)
                if self.step_cost_ema == 0:
                    self.step_cost_ema = spent_this_step
                else:
                    self.step_cost_ema = 0.7 * self.step_cost_ema + 0.3 * spent_this_step
            self.last_remaining = remaining_after

    # --- noise-reduction: re-execute top candidates multiple times ---
    def reduce_noise(self) -> None:
        good = [n for n in self.nodes if not n["is_bug"]
                and isinstance(n["metric"], (int, float)) and n["code"]]
        if not good:
            return
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        top = good[:RERUN_TOP_K]
        # Round-robin reruns: give each top node one extra run, then another, up to MAX.
        for round_idx in range(MAX_RERUNS_PER_NODE):
            for n in top:
                if len(self.reruns.get(n["id"], [])) > round_idx:
                    continue  # already has a run for this round
                if _remaining() < 0.005:
                    return
                try:
                    res = execute(n["code"], node_id=f"{n['id']}_r{round_idx}")
                except Exception:
                    return
                if res.get("exit_code") != 0 or res.get("timed_out"):
                    continue
                m = parse_score(res["stdout"])
                if m is None:
                    continue
                self.reruns.setdefault(n["id"], []).append(m)

    # --- final selection: best by mean, tie-break by min (pessimistic) ---
    def select_final(self) -> dict:
        try:
            self.reduce_noise()
        except BudgetExhausted:
            pass
        except Exception:
            pass
        good = [n for n in self.nodes if not n["is_bug"]
                and isinstance(n["metric"], (int, float)) and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        # Rank by (mean, min) — prefer high mean, break ties by higher min (more robust).
        return max(good, key=lambda n: (self.mean_metric(n), self.min_metric(n), n["metric"]))
