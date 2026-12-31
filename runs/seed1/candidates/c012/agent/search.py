"""Tree search over candidate solutions: draft / debug / improve.

Changes vs c008:
- Lower budget gates so reruns actually fire (0.01 inline, 0.002 final).
- Widen CONTENDER_DELTA to 0.05 so near-ties on coarse metrics (oracleqa step=1/60) trigger reruns.
- Rerun the current leader too when it's a singleton, to firm up the comparison.
- Periodic 'pulse' rerun: every PULSE_EVERY steps, rerun the top singleton even if no new contender.
- Median-of-runs for selection, with singleton penalty.
- Blacklist parents with >=2 recent timeouts to avoid wasting budget on the same dead branch.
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
PARENT_TEMP = 0.02
CONTENDER_DELTA = 0.05
MIN_BUDGET_FOR_INLINE_RERUN = 0.01
MIN_BUDGET_FOR_FINAL_RERUN = 0.002
PULSE_EVERY = 4
MAX_PARENT_TIMEOUTS = 2
SCORE_RE = re.compile(r"PUBLIC_SCORE:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")


def parse_score(output: str):
    matches = SCORE_RE.findall(output)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _median(xs):
    if not xs:
        return float("-inf")
    s = sorted(xs)
    n = len(s)
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        self.reruns: dict[str, list[float]] = {}
        self.parent_timeouts: dict[str, int] = {}
        self._steps = 0

    def history(self, include_best_code: bool = True) -> str:
        if not self.nodes:
            return "(none yet)"
        shown = self.nodes[-HISTORY_WINDOW:]
        prefix = (f"({len(self.nodes) - len(shown)} earlier attempts omitted)\n"
                  if len(shown) < len(self.nodes) else "")
        lines = []
        for n in shown:
            if n["is_bug"]:
                tag = "BUG"
            elif isinstance(n["metric"], (int, float)):
                k = self.num_runs(n)
                med = self.median_metric(n)
                mean = self.mean_metric(n)
                if k > 1:
                    tag = f"metric~{med:.4f} (n={k}, mean={mean:.4f})"
                else:
                    tag = f"metric={mean:.4f}"
            else:
                tag = "metric=?"
            plan = (n["plan"] or "").replace("\n", " ")[:140]
            summ = (n["summary"] or "").replace("\n", " ")[:140]
            lines.append(f"- {n['id']} ({n['op']}): {tag}. plan: {plan} | review: {summ}")
        hist = prefix + "\n".join(lines)
        if include_best_code:
            best = self.best_node()
            if best is not None:
                hist += (f"\n\nBest so far ({best['id']}, metric={self.median_metric(best):.4f}):\n"
                         f"```python\n{best['code']}\n```")
        return hist

    def good_nodes(self):
        return [n for n in self.nodes if not n["is_bug"]
                and isinstance(n["metric"], (int, float)) and n["code"]]

    def best_node(self):
        good = self.good_nodes()
        if not good:
            return None
        return max(good, key=lambda n: self.median_metric(n))

    def all_metrics(self, n: dict) -> list:
        vals = [n["metric"]] + self.reruns.get(n["id"], [])
        return [v for v in vals if isinstance(v, (int, float))]

    def mean_metric(self, n: dict) -> float:
        vals = self.all_metrics(n)
        return sum(vals) / len(vals) if vals else float("-inf")

    def median_metric(self, n: dict) -> float:
        return _median(self.all_metrics(n))

    def num_runs(self, n: dict) -> int:
        return 1 + len(self.reruns.get(n["id"], []))

    def remaining_budget(self) -> float:
        try:
            return float(status().get("remaining", 0.0))
        except Exception:
            return 0.0

    def pick_parent(self):
        good = [n for n in self.good_nodes()
                if self.parent_timeouts.get(n["id"], 0) < MAX_PARENT_TIMEOUTS]
        if not good:
            good = self.good_nodes()
        if not good:
            return None
        good.sort(key=lambda n: self.median_metric(n), reverse=True)
        top = good[:PARENT_TOPK]
        best_m = self.median_metric(top[0])
        weights = [math.exp((self.median_metric(n) - best_m) / max(PARENT_TEMP, 1e-6)) for n in top]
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

    def _run_rerun(self, node: dict, tag: str) -> bool:
        try:
            res = execute(node["code"], node_id=node["id"] + tag)
        except BudgetExhausted:
            raise
        except Exception:
            return False
        if res.get("timed_out") or res.get("exit_code") != 0:
            return False
        m = parse_score(res["stdout"])
        if m is None:
            return False
        self.reruns.setdefault(node["id"], []).append(m)
        return True

    def maybe_inline_rerun(self, new_node: dict) -> None:
        if self.remaining_budget() < MIN_BUDGET_FOR_INLINE_RERUN:
            return
        best = self.best_node()
        if best is None:
            return
        best_m = self.median_metric(best)
        # Rerun new node if it's a contender and still a singleton.
        if (not new_node["is_bug"] and isinstance(new_node["metric"], (int, float))
                and self.num_runs(new_node) == 1):
            new_m = self.median_metric(new_node)
            if new_m >= best_m - CONTENDER_DELTA:
                self._run_rerun(new_node, "_ir")
        # Also rerun the leader itself if it is still a singleton (confirms the top).
        if self.remaining_budget() < MIN_BUDGET_FOR_INLINE_RERUN:
            return
        if best is not new_node and self.num_runs(best) == 1:
            self._run_rerun(best, "_lr")

    def pulse_rerun(self) -> None:
        if self.remaining_budget() < MIN_BUDGET_FOR_INLINE_RERUN:
            return
        good = sorted(self.good_nodes(), key=lambda n: self.median_metric(n), reverse=True)
        top = good[:RERUN_TOP_K]
        if not top:
            return
        leader_m = self.median_metric(top[0])
        contenders = [n for n in top if self.median_metric(n) >= leader_m - CONTENDER_DELTA]
        if not contenders:
            return
        contenders.sort(key=lambda n: (self.num_runs(n), -self.median_metric(n)))
        self._run_rerun(contenders[0], "_p")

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
                "prompt_chars": len(prompt), "timed_out": bool(res.get("timed_out"))}
        if parent:
            parent["children"].append(nid)
            if node["timed_out"] or node["is_bug"]:
                self.parent_timeouts[parent["id"]] = self.parent_timeouts.get(parent["id"], 0) + 1
        self.nodes.append(node)
        self._steps += 1
        with Path("/work/trace.jsonl").open("a") as f:
            f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug", "metric",
                                                     "summary", "prompt_chars")}) + "\n")
        try:
            self.maybe_inline_rerun(node)
            if self._steps % PULSE_EVERY == 0:
                self.pulse_rerun()
        except BudgetExhausted:
            raise
        except Exception:
            pass
        return node

    def run(self) -> None:
        while True:
            self.step()

    def reduce_noise(self) -> None:
        good = self.good_nodes()
        if not good:
            return
        good.sort(key=lambda n: self.median_metric(n), reverse=True)
        top = good[:RERUN_TOP_K]
        leader_m = self.median_metric(top[0])
        contenders = [n for n in top if self.median_metric(n) >= leader_m - CONTENDER_DELTA]
        if not contenders:
            return
        for _ in range(30):
            if self.remaining_budget() < MIN_BUDGET_FOR_FINAL_RERUN:
                return
            contenders.sort(key=lambda n: (self.num_runs(n), -self.median_metric(n)))
            target = contenders[0]
            if not self._run_rerun(target, "_r"):
                # move it to the back to avoid retry-looping on a broken node
                contenders.append(contenders.pop(0))
                if all(self.num_runs(n) >= 1 for n in contenders):
                    # if first contender keeps failing, remove it
                    contenders = contenders[1:]
                    if not contenders:
                        return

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
            med = self.median_metric(n)
            k = self.num_runs(n)
            adj = med - 0.5 * sigma / math.sqrt(k)
            return (adj, k, med)

        return max(good, key=score)
