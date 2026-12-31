"""Tree search over candidate solutions: draft / debug / improve.

Changes vs c008:
- MIN_BUDGET_FOR_INLINE_RERUN lowered from 0.03 to 0.004 so inline reruns actually fire.
- RESERVE_BUDGET: main loop stops when remaining < 0.035, concentrating residual budget on
  end-of-run reduce_noise reruns of the top-K contenders.
- CONTENDER_DELTA widened from 0.03 to 0.05 (oracleqa step 1/60; noise bigger than 0.03).
- On a new node that ties-or-beats the leader, also opportunistically rerun the leader itself
  (so both get k>=2 and the UCB-style selector can distinguish them).
- Final selection uses k's directly: ties on mean broken by larger k.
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

NUM_DRAFTS = 3
DEBUG_PROB = 0.35
MAX_DEBUG_DEPTH = 2
RERUN_TOP_K = 4
HISTORY_WINDOW = 12
PARENT_TOPK = 3
PARENT_TEMP = 0.02  # softmax temperature on metric differences
CONTENDER_DELTA = 0.05  # inline-rerun when within this of the leader
MIN_BUDGET_FOR_INLINE_RERUN = 0.004
MIN_BUDGET_FOR_FINAL_RERUN = 0.003
RESERVE_BUDGET = 0.035  # stop main loop when remaining drops below this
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

    def all_metrics(self, n: dict) -> list:
        vals = [n["metric"]] + self.reruns.get(n["id"], [])
        return [v for v in vals if isinstance(v, (int, float))]

    def mean_metric(self, n: dict) -> float:
        vals = self.all_metrics(n)
        return sum(vals) / len(vals) if vals else float("-inf")

    def num_runs(self, n: dict) -> int:
        return 1 + len(self.reruns.get(n["id"], []))

    def remaining_budget(self) -> float:
        try:
            return float(status().get("remaining", 0.0))
        except Exception:
            return 0.0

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
        if random.random() < 0.12 and len(drafts) < NUM_DRAFTS + 3:
            return "draft", None
        return "improve", self.pick_parent()

    def _rerun_once(self, node: dict, suffix: str) -> bool:
        if self.remaining_budget() < MIN_BUDGET_FOR_INLINE_RERUN:
            return False
        try:
            res = execute(node["code"], node_id=node["id"] + suffix)
        except BudgetExhausted:
            raise
        except Exception:
            return False
        if res.get("exit_code") != 0 or res.get("timed_out"):
            return False
        m = parse_score(res["stdout"])
        if m is None:
            return False
        self.reruns.setdefault(node["id"], []).append(m)
        return True

    # --- inline rerun of any contender, not only the best ---
    def maybe_inline_rerun(self, new_node: dict) -> None:
        if new_node["is_bug"] or not isinstance(new_node["metric"], (int, float)):
            return
        if self.num_runs(new_node) > 1:
            return
        best = self.best_node()
        if best is None:
            return
        best_m = self.mean_metric(best)
        new_m = self.mean_metric(new_node)
        if new_m < best_m - CONTENDER_DELTA:
            return
        self._rerun_once(new_node, "_ir")
        # If the new node ties or beats leader AND leader is a singleton, firm up leader too.
        if best is not new_node and self.num_runs(best) == 1 and new_m >= best_m - 1e-9:
            self._rerun_once(best, "_ir")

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
            self.maybe_inline_rerun(node)
        except BudgetExhausted:
            raise
        except Exception:
            pass
        return node

    def run(self) -> None:
        while True:
            # Reserve some budget for end-of-run reduce_noise.
            if self.remaining_budget() < RESERVE_BUDGET:
                return
            self.step()

    # --- end-of-run noise-reduction reruns on top-K, repeated rounds ---
    def reduce_noise(self) -> None:
        good = self.good_nodes()
        if not good:
            return
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        top = good[:RERUN_TOP_K]
        leader_m = self.mean_metric(top[0])
        contenders = [n for n in top if self.mean_metric(n) >= leader_m - CONTENDER_DELTA]
        if not contenders:
            return
        max_rounds = 30
        for _ in range(max_rounds):
            if self.remaining_budget() < MIN_BUDGET_FOR_FINAL_RERUN:
                return
            contenders.sort(key=lambda n: (self.num_runs(n), -self.mean_metric(n)))
            target = contenders[0]
            try:
                res = execute(target["code"], node_id=target["id"] + "_r")
            except BudgetExhausted:
                return
            except Exception:
                return
            if res.get("timed_out"):
                continue
            if res.get("exit_code") != 0:
                continue
            m = parse_score(res["stdout"])
            if m is None:
                continue
            self.reruns.setdefault(target["id"], []).append(m)

    # --- empirical noise estimate across the fleet of top nodes ---
    def _fleet_sigma(self) -> float:
        samples = []
        for n in self.good_nodes():
            vals = self.all_metrics(n)
            if len(vals) >= 2:
                mu = sum(vals) / len(vals)
                for v in vals:
                    samples.append((v - mu) ** 2)
        if not samples:
            return 0.03
        var = sum(samples) / len(samples)
        return max(math.sqrt(var), 1e-4)

    # --- final selection: UCB-style lower bound favoring confirmed nodes ---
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
        sigma = self._fleet_sigma()
        def score(n):
            m = self.mean_metric(n)
            k = self.num_runs(n)
            # penalize singletons: effective score = mean - 0.5*sigma/sqrt(k)
            adj = m - 0.5 * sigma / math.sqrt(k)
            # tiebreakers: higher k, then higher raw mean
            return (adj, k, m)
        return max(good, key=score)
