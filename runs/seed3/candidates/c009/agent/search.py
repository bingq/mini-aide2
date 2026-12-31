"""Tree search with online re-evaluation of close competitors and LCB final selection."""

import json
import math
import random
from pathlib import Path

from client import llm, status
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review

NUM_DRAFTS = 4
DEBUG_PROB = 0.5
MAX_DEBUG_DEPTH = 3
REEVAL_TOP = 5
REEVAL_RUNS = 5             # extra end-of-run runs per top candidate
REEVAL_RESERVE_FRAC = 0.14  # bigger reserve: selection matters a lot on noisy tasks
IMPROVE_TOPK = 3
IMPROVE_TEMP = 0.03
STAGNATION_PENALTY = 0.015
ONLINE_REEVAL_BAND = 0.04
ONLINE_REEVAL_BUDGET_FRAC = 0.40
MAX_ONLINE_REEVALS_PER_STEP = 2
SINGLETON_PRIOR_STD = 0.05  # LCB prior std for 1-sample nodes
LCB_C = 1.0


def _parse_public_score(output: str):
    for line in output.splitlines()[::-1]:
        line = line.strip()
        if line.startswith("PUBLIC_SCORE:"):
            try:
                return float(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


def _mean(ms):
    return sum(ms) / len(ms) if ms else None


def _std(ms):
    if len(ms) < 2:
        return 0.0
    m = _mean(ms)
    return math.sqrt(sum((x - m) ** 2 for x in ms) / (len(ms) - 1))


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        self._reeval_done = False
        self._total_budget = None

    # --- history ---
    def _best_distinct(self, limit: int = 2):
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        seen = {}
        for n in sorted(good, key=lambda x: _mean(x["metrics"]) or x["metric"], reverse=True):
            seen.setdefault(n["code"], n)
        return list(seen.values())[:limit]

    def history(self, include_full_ids=None) -> str:
        include_full = set(include_full_ids or [])
        for n in self._best_distinct(2):
            include_full.add(n["id"])
        parts = []
        for n in self.nodes:
            mean_m = _mean(n["metrics"]) if n["metrics"] else None
            if n["is_bug"]:
                result = "BUG"
            elif len(n["metrics"]) > 1:
                result = f"metric={mean_m:.4f} (n={len(n['metrics'])}, std={_std(n['metrics']):.3f})"
            else:
                result = f"metric={n['metric']}"
            head = f"## Attempt {n['id']} ({n['op']}, parent={n['parent']})\nResult: {result}\n"
            head += f"Plan: {n['plan'][:600]}\n"
            if n["summary"]:
                head += f"Summary: {n['summary'][:300]}\n"
            if n["id"] in include_full and n["code"]:
                head += f"Code:\n```python\n{n['code']}\n```\n"
                tail = n["output"][-1500:] if n["is_bug"] else n["output"][-500:]
                if tail:
                    head += f"Output tail:\n{tail}\n"
            parts.append(head)
        return "\n".join(parts) if parts else "(none yet)"

    # --- search policy ---
    def _pick_improve_parent(self):
        good = self._best_distinct(IMPROVE_TOPK)
        if not good:
            return None
        logits = []
        for n in good:
            stagn = 0
            for cid in n["children"]:
                c = next((x for x in self.nodes if x["id"] == cid), None)
                if c is None:
                    continue
                cm = _mean(c["metrics"]) if c["metrics"] else None
                nm = _mean(n["metrics"]) if n["metrics"] else n["metric"]
                if c["is_bug"] or cm is None or cm <= nm:
                    stagn += 1
            nm = _mean(n["metrics"]) if n["metrics"] else n["metric"]
            robust_bonus = 0.002 * math.sqrt(len(n["metrics"]))
            logits.append((nm + robust_bonus) / max(IMPROVE_TEMP, 1e-6)
                          - STAGNATION_PENALTY * stagn / max(IMPROVE_TEMP, 1e-6))
        m = max(logits)
        weights = [math.exp(l - m) for l in logits]
        s = sum(weights)
        weights = [w / s for w in weights]
        r = random.random()
        acc = 0.0
        for n, w in zip(good, weights):
            acc += w
            if r <= acc:
                return n
        return good[-1]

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
        parent = self._pick_improve_parent()
        if parent is None:
            return "draft", None
        return "improve", parent

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history())
        elif op == "improve":
            best = self._best_distinct(1)
            best_node = best[0] if best else parent
            prompt = improve_prompt(self.task_md, parent, best_node, self.history([parent["id"]]))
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
        verdict = review(self.task_md, code or "", output)
        node = {"id": nid, "op": op, "parent": parent["id"] if parent else None, "plan": plan,
                "code": code or "", "output": output, "is_bug": verdict["is_bug"],
                "metric": verdict["metric"], "summary": verdict["summary"], "children": [],
                "debug_depth": (parent["debug_depth"] + 1) if op == "debug" else 0,
                "metrics": [verdict["metric"]] if verdict["metric"] is not None else [],
                "prompt_chars": len(prompt)}
        if parent:
            parent["children"].append(nid)
        self.nodes.append(node)
        with Path("/work/trace.jsonl").open("a") as f:
            f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug", "metric",
                                                     "summary", "prompt_chars")}) + "\n")
        self._maybe_online_reeval(node)
        return node

    def _extra_eval(self, n: dict) -> bool:
        """Run one extra evaluation of node n; return True if a metric was recorded."""
        rid = f"{n['id']}_re{len(n['metrics'])}"
        try:
            res = execute(n["code"], node_id=rid)
        except Exception:
            return False
        out = (res["stdout"] + "\n" + res["stderr"]).strip()
        m = _parse_public_score(out)
        if m is not None:
            n["metrics"].append(m)
            return True
        return False

    def _maybe_online_reeval(self, new_node: dict) -> None:
        """Add extra evals for close competitors so the public signal we use for parent selection
        and final selection is less noisy. Trigger when the new node either beats the current
        best, or is within ONLINE_REEVAL_BAND of it; and always keep the current best eval-rich."""
        if new_node["is_bug"] or new_node["metric"] is None:
            return
        rem = self._remaining()
        if rem is None or self._total_budget is None:
            return
        if rem < ONLINE_REEVAL_BUDGET_FRAC * self._total_budget:
            return
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if len(good) < 2:
            return
        best = max(good, key=lambda n: _mean(n["metrics"]) or n["metric"])
        best_mean = _mean(best["metrics"]) or best["metric"]
        new_mean = _mean(new_node["metrics"]) or new_node["metric"]
        band = max(ONLINE_REEVAL_BAND, 0.03 * max(1e-6, abs(best_mean)))
        # Close competitor if within band of best, or has become the new best.
        close = new_mean >= best_mean - band
        if not close:
            return
        to_eval = []
        # Re-evaluate new_node if it's close/new best (reduce its noise).
        if new_node is not best or len(new_node["metrics"]) < 2:
            to_eval.append(new_node)
        # Also pull up the incumbent best so comparisons are symmetric.
        if best is not new_node and len(best["metrics"]) < 3 and best["code"] != new_node["code"]:
            to_eval.append(best)
        count = 0
        for n in to_eval:
            if count >= MAX_ONLINE_REEVALS_PER_STEP:
                break
            rem = self._remaining()
            if rem is None or rem < 0.03 * self._total_budget:
                return
            if self._extra_eval(n):
                count += 1

    def _remaining(self):
        try:
            st = status()
        except Exception:
            return None
        rem = st.get("remaining")
        spent = st.get("spent")
        if rem is not None and spent is not None and self._total_budget is None:
            self._total_budget = rem + spent
        return rem

    def run(self) -> None:
        while True:
            if not self._reeval_done:
                rem = self._remaining()
                if rem is not None and self._total_budget is not None:
                    thresh = max(0.015, REEVAL_RESERVE_FRAC * self._total_budget)
                    if rem <= thresh:
                        self._reevaluate_top()
                        self._reeval_done = True
            self.step()

    def _reevaluate_top(self) -> None:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return
        seen = {}
        for n in sorted(good, key=lambda x: _mean(x["metrics"]) or x["metric"], reverse=True):
            seen.setdefault(n["code"], n)
        uniq = list(seen.values())
        top = sorted(uniq, key=lambda n: _mean(n["metrics"]) or n["metric"], reverse=True)[:REEVAL_TOP]
        # Round-robin so even if we run out mid-way, all top nodes get at least one extra sample.
        for r in range(REEVAL_RUNS):
            for n in top:
                rem = self._remaining()
                if rem is not None and rem <= 0.002:
                    return
                self._extra_eval(n)

    def select_final(self) -> dict:
        if not self._reeval_done:
            try:
                self._reevaluate_top()
                self._reeval_done = True
            except Exception:
                pass
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}

        def lcb(n):
            ms = n["metrics"] or [n["metric"]]
            k = len(ms)
            m = sum(ms) / k
            if k < 2:
                # Use a conservative prior std for singletons so a lone high score doesn't win
                # over multi-sample competitors near the top.
                return m - LCB_C * SINGLETON_PRIOR_STD
            s = _std(ms)
            # Blend sample std with prior to stabilize at small k.
            s_eff = math.sqrt((s * s * (k - 1) + SINGLETON_PRIOR_STD ** 2) / k)
            return m - LCB_C * s_eff / math.sqrt(k)

        def key(n):
            return (lcb(n), len(n["metrics"] or [n["metric"]]))

        best = max(good, key=key)
        best = dict(best)
        ms = best.get("metrics") or [best["metric"]]
        best["metric"] = sum(ms) / len(ms)
        return best
