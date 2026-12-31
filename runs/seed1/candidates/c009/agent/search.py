"""Tree search over candidate solutions: draft / debug / improve.

Changes vs c008:
- Adaptive parent exploration: when improves stall (no improvement over the
  current best for STALE_WINDOW steps) warm up the parent softmax temperature
  and widen the top-K pool, so the search escapes local optima.
- Wider contender band for reruns (CONTENDER_DELTA 0.03 -> 0.05), so the public
  metric's coarseness (e.g. 1/60 on oracleqa) still triggers disambiguation.
- RERUN_TOP_K 4 -> 6 so final noise-reduction covers more near-leaders.
- Final selection: singleton penalty widened from 0.5 to 0.7 * sigma/sqrt(k).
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
RERUN_TOP_K = 6
HISTORY_WINDOW = 12
PARENT_TOPK = 3
PARENT_TOPK_STALE = 5
PARENT_TEMP = 0.02         # greedy when fresh
PARENT_TEMP_STALE = 0.08   # more diverse when stale
STALE_WINDOW = 5           # improves without improvement -> warm up
CONTENDER_DELTA = 0.05
MIN_BUDGET_FOR_INLINE_RERUN = 0.03
MIN_BUDGET_FOR_FINAL_RERUN = 0.005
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
        self._best_metric_seen = float("-inf")
        self._stale_improves = 0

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

    # --- adaptive parent selection ---
    def pick_parent(self):
        good = self.good_nodes()
        if not good:
            return None
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        stale = self._stale_improves >= STALE_WINDOW
        topk = PARENT_TOPK_STALE if stale else PARENT_TOPK
        temp = PARENT_TEMP_STALE if stale else PARENT_TEMP
        top = good[:topk]
        best_m = self.mean_metric(top[0])
        weights = [math.exp((self.mean_metric(n) - best_m) / max(temp, 1e-6)) for n in top]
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
        # when stale, occasionally force a fresh draft to inject diversity
        draft_prob = 0.12
        if self._stale_improves >= STALE_WINDOW:
            draft_prob = 0.25
        if random.random() < draft_prob and len(drafts) < NUM_DRAFTS + 4:
            return "draft", None
        return "improve", self.pick_parent()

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
        if self.remaining_budget() < MIN_BUDGET_FOR_INLINE_RERUN:
            return
        try:
            res = execute(new_node["code"], node_id=new_node["id"] + "_ir")
        except BudgetExhausted:
            raise
        except Exception:
            return
        if res.get("exit_code") != 0 or res.get("timed_out"):
            return
        m = parse_score(res["stdout"])
        if m is not None:
            self.reruns.setdefault(new_node["id"], []).append(m)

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
        # Update stale counter: any time an improve fails to beat the leader we count it.
        if op == "improve":
            if not is_bug and isinstance(metric, (int, float)) and metric > self._best_metric_seen + 1e-9:
                self._best_metric_seen = metric
                self._stale_improves = 0
            else:
                self._stale_improves += 1
        elif op == "draft":
            # a successful draft that beats best also resets staleness
            if not is_bug and isinstance(metric, (int, float)) and metric > self._best_metric_seen + 1e-9:
                self._best_metric_seen = metric
                self._stale_improves = 0
        # opportunistic rerun of the new candidate if it's a contender
        try:
            self.maybe_inline_rerun(node)
        except BudgetExhausted:
            raise
        except Exception:
            pass
        return node

    def run(self) -> None:
        while True:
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
            adj = m - 0.7 * sigma / math.sqrt(k)
            return (adj, k, m)
        return max(good, key=score)
