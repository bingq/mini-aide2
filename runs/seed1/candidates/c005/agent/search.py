"""Tree search over candidate solutions: draft / debug / improve.

Changes vs c003:
- Improve prompts include a short list of sibling attempts (same parent) so the model
  is less likely to produce near-duplicate children. This directly attacks the pattern
  seen in oracleqa_r0 where ~10 siblings of n014 all landed in a tight band.
- Stall-break: if no new global best for STALL_LIMIT iterations, force an extra draft
  (bounded by MAX_EXTRA_DRAFTS) instead of improving the same anchor again.
- Inline rerun now also targets near-tied runners-up (within TIE_TOL) so that a lucky
  singleton cannot easily beat a confirmed node at final-selection time.
- Final selection uses a shrinkage score (singletons pulled toward the fleet mean) and
  among near-ties prefers the node with more runs.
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
MAX_EXTRA_DRAFTS = 3        # extra drafts allowed via the stall-break path
DEBUG_PROB = 0.35
MAX_DEBUG_DEPTH = 2
RERUN_TOP_K = 3
HISTORY_WINDOW = 12
SIBLING_WINDOW = 6          # how many siblings to show in improve prompts
PARENT_TOPK = 4
PARENT_TEMP = 0.03
INLINE_RERUN_PROB = 0.45
STALL_LIMIT = 6             # iters without new global best before forcing a draft
TIE_TOL = 0.005             # relative tolerance for near-tie detection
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
        self._best_metric_seen: float = float("-inf")
        self._iters_since_improve: int = 0
        self._extra_drafts: int = 0

    # --- compact history ---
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

    def siblings_text(self, parent_id: str) -> str:
        """Compact listing of prior attempts that share the same parent."""
        sibs = [n for n in self.nodes if n.get("parent") == parent_id]
        if not sibs:
            return "(no sibling attempts yet)"
        sibs = sibs[-SIBLING_WINDOW:]
        lines = []
        for n in sibs:
            if n["is_bug"]:
                tag = "BUG"
            elif isinstance(n["metric"], (int, float)):
                tag = f"metric={self.mean_metric(n):.4f}"
            else:
                tag = "metric=?"
            plan = (n["plan"] or "").replace("\n", " ")[:160]
            lines.append(f"- {n['id']}: {tag}. plan: {plan}")
        return "\n".join(lines)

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
        # Stall-break: if no new best for a while, diversify with an extra draft.
        if (self._iters_since_improve >= STALL_LIMIT and
                self._extra_drafts < MAX_EXTRA_DRAFTS):
            self._iters_since_improve = 0
            self._extra_drafts += 1
            return "draft", None
        if random.random() < 0.12 and len(drafts) < NUM_DRAFTS + MAX_EXTRA_DRAFTS:
            return "draft", None
        return "improve", self.pick_parent()

    # --- inline rerun of best / near-tied runners-up ---
    def maybe_inline_rerun(self) -> None:
        good = self.good_nodes()
        if not good:
            return
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        best = good[0]
        best_m = self.mean_metric(best)
        candidates = []
        if self.num_runs(best) == 1:
            candidates.append(best)
        for n in good[1:3]:
            if (self.num_runs(n) == 1 and
                    abs(self.mean_metric(n) - best_m) <= TIE_TOL * max(abs(best_m), 1e-6)):
                candidates.append(n)
        if not candidates:
            return
        if random.random() > INLINE_RERUN_PROB:
            return
        try:
            remaining = status().get("remaining", 0.0)
        except Exception:
            return
        if remaining < 0.02:
            return
        target = candidates[0]
        try:
            res = execute(target["code"], node_id=target["id"] + "_ir")
        except BudgetExhausted:
            raise
        except Exception:
            return
        if res.get("exit_code") != 0 or res.get("timed_out"):
            return
        m = parse_score(res["stdout"])
        if m is not None:
            self.reruns.setdefault(target["id"], []).append(m)

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history(include_best_code=True))
        elif op == "improve":
            siblings = self.siblings_text(parent["id"])
            prompt = improve_prompt(self.task_md, parent,
                                    self.history(include_best_code=False),
                                    siblings=siblings)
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
        # stall tracking
        if not is_bug and isinstance(metric, (int, float)):
            if metric > self._best_metric_seen + 1e-9:
                self._best_metric_seen = metric
                self._iters_since_improve = 0
            else:
                self._iters_since_improve += 1
        else:
            self._iters_since_improve += 1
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

    # --- end-of-run noise-reduction reruns on top-K ---
    def reduce_noise(self) -> None:
        good = self.good_nodes()
        if not good:
            return
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        top = good[:RERUN_TOP_K]
        top.sort(key=lambda n: self.num_runs(n))
        for n in top:
            try:
                remaining = status().get("remaining", 0.0)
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

    # --- final selection: shrinkage + prefer-more-confirmed among near-ties ---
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
        mean_of_means = sum(self.mean_metric(n) for n in good) / len(good)

        def shrunk(n):
            m = self.mean_metric(n)
            k = self.num_runs(n)
            return 0.85 * m + 0.15 * mean_of_means if k == 1 else m

        good.sort(key=lambda n: shrunk(n), reverse=True)
        top_s = shrunk(good[0])
        tol = TIE_TOL * max(abs(top_s), 1e-6)
        tied = [n for n in good if shrunk(n) >= top_s - tol]
        # Among near-ties, prefer more runs, then higher mean, then higher shrunk score.
        tied.sort(key=lambda n: (self.num_runs(n), self.mean_metric(n), shrunk(n)), reverse=True)
        return tied[0]
