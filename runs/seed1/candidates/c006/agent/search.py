"""Tree search over candidate solutions: draft / debug / improve.

Changes vs c003:
- reduce_noise does multiple passes, rerunning top-K by fewest-runs until budget is low.
- select_final uses an LCB-style score (mean - c / sqrt(n)) favoring confirmed nodes.
- Slightly higher INLINE_RERUN_PROB and wider PARENT_TOPK.
"""

import json
import math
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
RERUN_TOP_K = 5
HISTORY_WINDOW = 12
PARENT_TOPK = 5
PARENT_TEMP = 0.03  # softmax temperature on metric differences
INLINE_RERUN_PROB = 0.40
FINAL_LCB_C = 0.03  # penalty constant for LCB-style final selection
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
        self.reruns: dict[str, list[float]] = {}

    # --- compact history ---
    def history(self, include_best_code: bool = True) -> str:
        if not self.nodes:
            return "(none yet)"
        shown = self.nodes[-HISTORY_WINDOW:]
        if len(shown) < len(self.nodes):
            prefix = f"({len(self.nodes) - len(shown)} earlier attempts omitted)\n"
        else:
            prefix = ""
        lines = []
        for n in shown:
            if n["is_bug"]:
                tag = "BUG"
            elif isinstance(n["metric"], (int, float)):
                tag = f"metric={self.mean_metric(n):.4f}"
                extra = len(self.reruns.get(n["id"], []))
                if extra:
                    tag += f" (n={1+extra})"
            else:
                tag = "metric=?"
            plan = (n["plan"] or "").replace("\n", " ")[:140]
            summ = (n["summary"] or "").replace("\n", " ")[:140]
            lines.append(f"- {n['id']} ({n['op']}): {tag}. plan: {plan} | review: {summ}")
        hist = prefix + "\n".join(lines)
        if include_best_code:
            best = self.best_node()
            if best is not None:
                hist += (f"\n\nBest so far ({best['id']}, metric={self.mean_metric(best):.4f}):\n"
                         f"```python\n{best['code']}\n```")
        return hist

    def good_nodes(self):
        return [n for n in self.nodes if not n["is_bug"]
                and isinstance(n["metric"], (int, float)) and n["code"]]

    def best_node(self):
        good = self.good_nodes()
        if not good:
            return None
        return max(good, key=lambda n: self.mean_metric(n))

    def mean_metric(self, n: dict) -> float:
        vals = [n["metric"]] + self.reruns.get(n["id"], [])
        vals = [v for v in vals if isinstance(v, (int, float))]
        return sum(vals) / len(vals) if vals else float("-inf")

    def num_runs(self, n: dict) -> int:
        return 1 + len(self.reruns.get(n["id"], []))

    # --- parent selection via softmax over top-K ---
    def pick_parent(self):
        good = self.good_nodes()
        if not good:
            return None
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        top = good[:PARENT_TOPK]
        best_m = self.mean_metric(top[0])
        weights = [math.exp((self.mean_metric(n) - best_m) / max(PARENT_TEMP, 1e-6)) for n in top]
        total = sum(weights)
        if total <= 0:
            return top[0]
        r = random.random() * total
        acc = 0.0
        for n, w in zip(top, weights):
            acc += w
            if r <= acc:
                return n
        return top[-1]

    def choose(self):
        drafts = [n for n in self.nodes if n["op"] == "draft"]
        if len(drafts) < NUM_DRAFTS:
            return "draft", None
        good = self.good_nodes()
        buggy_leaves = [n for n in self.nodes if n["is_bug"] and not n["children"]
                        and n["debug_depth"] < MAX_DEBUG_DEPTH]
        if buggy_leaves and random.random() < DEBUG_PROB:
            return "debug", random.choice(buggy_leaves)
        if not good:
            return "draft", None
        if random.random() < 0.15 and len(drafts) < NUM_DRAFTS + 3:
            return "draft", None
        return "improve", self.pick_parent()

    # --- optionally rerun the current best to firm up its estimate ---
    def maybe_inline_rerun(self) -> None:
        best = self.best_node()
        if best is None:
            return
        if self.num_runs(best) > 1:
            return
        if random.random() > INLINE_RERUN_PROB:
            return
        try:
            remaining = status().get("remaining", 0.0)
        except Exception:
            return
        if remaining < 0.02:
            return
        try:
            res = execute(best["code"], node_id=best["id"] + "_ir")
        except BudgetExhausted:
            raise
        except Exception:
            return
        if res.get("exit_code") != 0 or res.get("timed_out"):
            return
        m = parse_score(res["stdout"])
        if m is not None:
            self.reruns.setdefault(best["id"], []).append(m)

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
        try:
            self.maybe_inline_rerun()
        except BudgetExhausted:
            raise
        except Exception:
            pass
        return node

    def run(self) -> None:
        while True:
            self.step()

    # --- end-of-run noise-reduction reruns on top-K, multiple passes ---
    def reduce_noise(self) -> None:
        good = self.good_nodes()
        if not good:
            return
        # Multiple passes: keep rerunning the least-sampled top-K until budget is near zero
        # or we've done a safety cap of passes.
        for _pass in range(6):
            good = self.good_nodes()
            if not good:
                return
            good.sort(key=lambda n: self.mean_metric(n), reverse=True)
            top = good[:RERUN_TOP_K]
            # Prioritize nodes with fewest runs so we equalize confidence.
            top.sort(key=lambda n: (self.num_runs(n), -self.mean_metric(n)))
            progressed = False
            for n in top:
                try:
                    remaining = status().get("remaining", 0.0)
                except Exception:
                    remaining = 0.0
                if remaining < 0.008:
                    return
                try:
                    suffix = f"_r{self.num_runs(n)}"
                    res = execute(n["code"], node_id=n["id"] + suffix)
                except BudgetExhausted:
                    return
                except Exception:
                    continue
                if res.get("exit_code") != 0 or res.get("timed_out"):
                    continue
                m = parse_score(res["stdout"])
                if m is None:
                    continue
                self.reruns.setdefault(n["id"], []).append(m)
                progressed = True
                # After each rerun, re-check budget before continuing the pass
                try:
                    remaining = status().get("remaining", 0.0)
                except Exception:
                    remaining = 0.0
                if remaining < 0.008:
                    return
            if not progressed:
                return
            # Cap total runs per node to avoid starving other candidates.
            if all(self.num_runs(n) >= 4 for n in top):
                return

    # --- final selection: LCB-style score favors confirmed strong nodes ---
    def select_final(self) -> dict:
        try:
            self.reduce_noise()
        except BudgetExhausted:
            pass
        except Exception:
            pass
        good = self.good_nodes()
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        def score(n):
            m = self.mean_metric(n)
            k = self.num_runs(n)
            lcb = m - FINAL_LCB_C / math.sqrt(k)
            return (lcb, k, m)
        return max(good, key=score)
