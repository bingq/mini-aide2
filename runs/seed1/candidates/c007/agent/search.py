"""Tree search over candidate solutions: draft / debug / improve.

Build on c003:
- Skip reviewer LLM call when a direct PUBLIC_SCORE is present (already done), and also when
  the output is empty/clearly a traceback; this saves budget vs c003 on buggy nodes.
- Add per-parent sibling summaries to improve prompts.
- Slight down-weight of over-explored parents in softmax, so secondary branches get tried.
- Tighter near-tie tie-break at final selection (prefer more-confirmed node within 0.3%).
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
RERUN_TOP_K = 3
HISTORY_WINDOW = 12
PARENT_TOPK = 4
PARENT_TEMP = 0.03
INLINE_RERUN_PROB = 0.3
SIBLING_PENALTY = 0.004  # per extra child beyond 3; applied in softmax scoring
TIE_TOL = 0.003          # relative near-tie tolerance in select_final
SCORE_RE = re.compile(r"PUBLIC_SCORE:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
TRACEBACK_RE = re.compile(r"(Traceback \(most recent call last\)|SyntaxError|NameError|"
                          r"TypeError|ValueError|ImportError|AttributeError|IndexError|"
                          r"KeyError|RuntimeError|ZeroDivisionError|MemoryError|"
                          r"FileNotFoundError|AssertionError)")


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

    def siblings_summary(self, parent) -> str:
        if parent is None or not parent.get("children"):
            return "(no siblings yet)"
        lines = []
        for cid in parent["children"][-8:]:
            c = self._by_id(cid)
            if c is None:
                continue
            if c["is_bug"]:
                tag = "BUG"
            elif isinstance(c["metric"], (int, float)):
                tag = f"metric={self.mean_metric(c):.4f}"
            else:
                tag = "metric=?"
            plan = (c["plan"] or "").replace("\n", " ")[:120]
            lines.append(f"- child {c['id']}: {tag}. plan: {plan}")
        return "\n".join(lines) if lines else "(no siblings yet)"

    def _by_id(self, nid):
        for n in self.nodes:
            if n["id"] == nid:
                return n
        return None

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

    # --- parent selection via softmax over top-K, with mild sibling penalty ---
    def pick_parent(self):
        good = self.good_nodes()
        if not good:
            return None
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        top = good[:PARENT_TOPK]
        scores = []
        for n in top:
            m = self.mean_metric(n)
            # down-weight parents that already have many children, to diversify.
            penalty = SIBLING_PENALTY * max(0, len(n.get("children", [])) - 3)
            scores.append(m - penalty)
        best_s = max(scores)
        weights = [math.exp((s - best_s) / max(PARENT_TEMP, 1e-6)) for s in scores]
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

    def _classify_without_review(self, res):
        """Return (metric, is_bug, summary) or None if we should fall back to the reviewer."""
        stdout = res.get("stdout", "") or ""
        stderr = res.get("stderr", "") or ""
        timed_out = res.get("timed_out", False)
        exit_code = res.get("exit_code", 1)
        direct = parse_score(stdout)
        if direct is not None and exit_code == 0 and not timed_out:
            return direct, False, f"public score parsed directly: {direct}"
        if timed_out:
            return None, True, "timeout"
        if exit_code != 0 and (TRACEBACK_RE.search(stderr) or TRACEBACK_RE.search(stdout)):
            # take last traceback line as summary
            tb = (stderr or stdout).strip().splitlines()
            last = tb[-1][:200] if tb else "error"
            return None, True, f"error: {last}"
        if exit_code != 0 and not stderr.strip() and not stdout.strip():
            return None, True, "non-zero exit, empty output"
        return None  # defer to reviewer

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history(include_best_code=True))
        elif op == "improve":
            base = improve_prompt(self.task_md, parent, self.history(include_best_code=False))
            sib = self.siblings_summary(parent)
            prompt = (base + f"\n\n# Siblings (previous children of {parent['id']})\n{sib}\n"
                      f"# Additional guidance\nMake a change that is DIFFERENT from the siblings "
                      f"above; do not repeat an approach already tried on this parent.")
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
        classified = self._classify_without_review(res)
        if classified is not None:
            metric, is_bug, summary = classified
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

    # --- final selection: within near-tie, prefer more-confirmed node ---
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
        good.sort(key=lambda n: self.mean_metric(n), reverse=True)
        top_mean = self.mean_metric(good[0])
        tol = TIE_TOL * max(abs(top_mean), 1e-6)
        tied = [n for n in good if self.mean_metric(n) >= top_mean - tol]
        tied.sort(key=lambda n: (self.num_runs(n), self.mean_metric(n)), reverse=True)
        return tied[0]
