"""Tree search over candidate solutions: draft / debug / improve.

Changes vs c008:
- Explicit rerun-phase: once remaining budget falls below RERUN_RESERVE we stop making
  LLM calls and spend the rest on executions of the top-K contenders (fewest-runs first),
  so noise reduction actually happens.
- Stall-triggered rerun of the leader: if improves have not beat the leader for
  STALL_LIMIT consecutive steps, we rerun the leader once to firm up its estimate, and
  occasionally pick the second-best parent instead to escape fixation.
- Softer parent softmax: PARENT_TOPK widened, PARENT_TEMP a bit higher.
- Inline rerun threshold scales with remaining budget (more aggressive early on).
- `reduce_noise` catches BudgetExhausted from `execute` itself, so all remaining budget
  is spent productively on executions.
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
PARENT_TOPK = 4
PARENT_TEMP = 0.03
CONTENDER_DELTA = 0.03
STALL_LIMIT = 5         # non-improving improve/debug steps before triggering a leader rerun
RERUN_RESERVE = 0.06    # once remaining budget falls below this, stop LLM calls, only rerun
MIN_BUDGET_FOR_INLINE_RERUN_LATE = 0.03
MIN_BUDGET_FOR_FINAL_RERUN = 0.0  # keep going until execute itself raises BudgetExhausted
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
        self._stall = 0
        self._best_mean_seen = float("-inf")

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
        # When stalled, bias toward non-leader parents to escape fixation.
        if self._stall >= STALL_LIMIT and len(top) >= 2 and random.random() < 0.5:
            return random.choice(top[1:])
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
        # When stalled, occasionally force an extra draft to diversify.
        if self._stall >= STALL_LIMIT and random.random() < 0.3:
            return "draft", None
        if random.random() < 0.12 and len(drafts) < NUM_DRAFTS + 3:
            return "draft", None
        return "improve", self.pick_parent()

    # --- inline rerun of any contender, scaled with remaining budget ---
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
        rem = self.remaining_budget()
        # Early in the run, rerun fairly aggressively; later, only strong contenders.
        if rem < MIN_BUDGET_FOR_INLINE_RERUN_LATE:
            return
        # Dynamic delta: with plenty of budget, we'll rerun anything close; with less, only top.
        delta = CONTENDER_DELTA if rem > 0.08 else CONTENDER_DELTA * 0.5
        if new_m < best_m - delta:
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

    def rerun_leader_for_stall(self) -> None:
        """Firm up the leader's estimate when improves keep failing to beat it."""
        best = self.best_node()
        if best is None:
            return
        if self.remaining_budget() < MIN_BUDGET_FOR_INLINE_RERUN_LATE:
            return
        try:
            res = execute(best["code"], node_id=best["id"] + "_sr")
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
        # Track stall against the best mean seen so far.
        if op in ("improve", "debug") and not is_bug and isinstance(metric, (int, float)):
            cur_best_mean = self.mean_metric(self.best_node()) if self.best_node() else float("-inf")
            if cur_best_mean > self._best_mean_seen + 1e-9:
                self._best_mean_seen = cur_best_mean
                self._stall = 0
            else:
                self._stall += 1
        # Opportunistic rerun of the new candidate.
        try:
            self.maybe_inline_rerun(node)
        except BudgetExhausted:
            raise
        except Exception:
            pass
        # If stalled hard, rerun the leader once to firm up its estimate.
        if self._stall >= STALL_LIMIT and self._stall % 3 == 0:
            try:
                self.rerun_leader_for_stall()
            except BudgetExhausted:
                raise
            except Exception:
                pass
        return node

    def run(self) -> None:
        """Main loop: stop issuing LLM calls once budget drops below RERUN_RESERVE;
        remaining budget is spent in select_final -> reduce_noise on executions only."""
        while True:
            if self.remaining_budget() < RERUN_RESERVE:
                return
            self.step()

    # --- end-of-run noise-reduction reruns on top-K, until BudgetExhausted ---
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
        # Keep executing until the budget actually runs out.
        while True:
            contenders.sort(key=lambda n: (self.num_runs(n), -self.mean_metric(n)))
            target = contenders[0]
            try:
                res = execute(target["code"], node_id=target["id"] + "_r")
            except BudgetExhausted:
                return
            except Exception:
                return
            if res.get("timed_out"):
                # Mark so we don't retry this one forever.
                self.reruns.setdefault(target["id"], [])
                contenders = [c for c in contenders if c["id"] != target["id"]]
                if not contenders:
                    return
                continue
            if res.get("exit_code") != 0:
                contenders = [c for c in contenders if c["id"] != target["id"]]
                if not contenders:
                    return
                continue
            m = parse_score(res["stdout"])
            if m is None:
                contenders = [c for c in contenders if c["id"] != target["id"]]
                if not contenders:
                    return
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

    # --- final selection: penalize singletons by sigma/sqrt(k) ---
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
            adj = m - 0.5 * sigma / math.sqrt(k)
            return (adj, k, m)
        return max(good, key=score)
