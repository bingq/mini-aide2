"""Tree search with adaptive online re-evaluation, code deduplication, and mean-based final selection."""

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
REEVAL_TOP = 4
TARGET_EVALS = 5             # try to reach this many evals for each top-K candidate
REEVAL_RESERVE_FRAC = 0.10
IMPROVE_TOPK = 3
IMPROVE_TEMP = 0.03
STAGNATION_PENALTY = 0.015
ONLINE_REEVAL_BAND = 0.03
ONLINE_REEVAL_BUDGET_FRAC = 0.5
MAX_ONLINE_REEVALS_PER_STEP = 2
NOISE_STD_THRESHOLD = 0.005   # if observed task noise is below this, skip online reeval
SINGLETON_PENALTY = 0.02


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
        # map code -> canonical node (first occurrence). All duplicate nodes share metrics via
        # this canonical node; we update canonical.metrics when any duplicate gets a new eval.
        self._by_code: dict[str, dict] = {}

    # --- dedup ---
    def _canon(self, node):
        """Return the canonical node with identical code (merges duplicate metrics)."""
        if not node["code"]:
            return node
        key = node["code"].strip()
        can = self._by_code.get(key)
        if can is None:
            self._by_code[key] = node
            return node
        return can

    def _merge_metric(self, node, metric):
        """Record a new PUBLIC_SCORE for a node; also propagate to canonical."""
        if metric is None:
            return
        node["metrics"].append(metric)
        can = self._canon(node)
        if can is not node:
            can["metrics"].append(metric)

    # --- history ---
    def _best_distinct(self, limit: int = 2):
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        # keep only canonical (first) occurrence per code
        seen = {}
        for n in sorted(good, key=lambda x: _mean(x["metrics"]) or x["metric"], reverse=True):
            key = n["code"].strip()
            if key not in seen:
                seen[key] = self._canon(n)
        return list(seen.values())[:limit]

    def history(self, include_full_ids=None) -> str:
        include_full = set(include_full_ids or [])
        for n in self._best_distinct(2):
            include_full.add(n["id"])
        parts = []
        for n in self.nodes:
            can = self._canon(n)
            ms = can["metrics"] if can["metrics"] else n["metrics"]
            mean_m = _mean(ms) if ms else None
            if n["is_bug"]:
                result = "BUG"
            elif len(ms) > 1:
                result = f"metric={mean_m:.4f} (n={len(ms)}, std={_std(ms):.3f})"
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
            prompt = improve_prompt(self.task_md, parent, self.history([parent["id"]]))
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
                "metrics": [],
                "prompt_chars": len(prompt)}
        if parent:
            parent["children"].append(nid)
        self.nodes.append(node)
        # Register under canonical code BEFORE adding the first metric, so merging works.
        if verdict["metric"] is not None and code:
            self._merge_metric(node, verdict["metric"])
        elif verdict["metric"] is not None:
            node["metrics"].append(verdict["metric"])
        with Path("/work/trace.jsonl").open("a") as f:
            f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug", "metric",
                                                     "summary", "prompt_chars")}) + "\n")
        self._maybe_online_reeval(node)
        return node

    def _task_noise_std(self):
        """Estimate the task's per-run noise std from nodes that already have multiple evals."""
        stds = []
        for n in self.nodes:
            if len(n["metrics"]) >= 2:
                stds.append(_std(n["metrics"]))
        if not stds:
            return None
        return sum(stds) / len(stds)

    def _maybe_online_reeval(self, new_node: dict) -> None:
        if new_node["is_bug"] or new_node["metric"] is None or not new_node["code"]:
            return
        rem = self._remaining()
        if rem is None or self._total_budget is None:
            return
        if rem < ONLINE_REEVAL_BUDGET_FRAC * self._total_budget:
            return
        # If task is clearly low-noise and the new node has a metric, skip online reeval.
        noise = self._task_noise_std()
        if noise is not None and noise < NOISE_STD_THRESHOLD:
            return
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if len(good) < 2:
            return
        # Deduplicate by code when identifying the best.
        best = max((self._canon(n) for n in good),
                   key=lambda n: _mean(n["metrics"]) or n["metric"])
        best_mean = _mean(best["metrics"]) or best["metric"]
        new_canon = self._canon(new_node)
        new_mean = _mean(new_canon["metrics"]) or new_canon["metric"]
        band = max(ONLINE_REEVAL_BAND, 0.03 * max(1e-6, abs(best_mean)))
        close = (best_mean - band) <= new_mean
        if not close:
            return
        # Do not waste runs if new_node code is a duplicate of best — metrics already merged.
        if new_canon is best:
            return
        to_eval = [new_canon]
        if len(best["metrics"]) < 2 and best["code"].strip() != new_canon["code"].strip():
            to_eval.append(best)
        count = 0
        for n in to_eval:
            if count >= MAX_ONLINE_REEVALS_PER_STEP:
                break
            rem = self._remaining()
            if rem is None or rem < 0.03 * self._total_budget:
                return
            rid = f"{n['id']}_ore{len(n['metrics'])}"
            try:
                res = execute(n["code"], node_id=rid)
            except Exception:
                return
            out = (res["stdout"] + "\n" + res["stderr"]).strip()
            m = _parse_public_score(out)
            if m is not None:
                self._merge_metric(n, m)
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
                    thresh = max(0.02, REEVAL_RESERVE_FRAC * self._total_budget)
                    if rem <= thresh:
                        self._reevaluate_top()
                        self._reeval_done = True
            self.step()

    def _reevaluate_top(self) -> None:
        """Round-robin extra evaluations on top-K deduplicated candidates until budget exhausted,
        prioritizing candidates that are under TARGET_EVALS, then any that remain close."""
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return
        # Deduplicate by code -> canonical.
        seen = {}
        for n in sorted(good, key=lambda x: _mean(x["metrics"]) or x["metric"], reverse=True):
            key = n["code"].strip()
            if key not in seen:
                seen[key] = self._canon(n)
        uniq = list(seen.values())
        top = sorted(uniq, key=lambda n: _mean(n["metrics"]) or n["metric"], reverse=True)[:REEVAL_TOP]
        # Skip reeval loops entirely on low-noise tasks after one sanity run each.
        noise = self._task_noise_std()
        max_evals = 2 if (noise is not None and noise < NOISE_STD_THRESHOLD) else TARGET_EVALS
        # Round-robin: in each pass evaluate each top candidate once, until all hit max_evals or
        # budget runs out.
        while True:
            progressed = False
            for n in top:
                rem = self._remaining()
                if rem is None or rem <= 0.003:
                    return
                if len(n["metrics"]) >= max_evals:
                    continue
                rid = f"{n['id']}_re{len(n['metrics'])}"
                try:
                    res = execute(n["code"], node_id=rid)
                except Exception:
                    return
                out = (res["stdout"] + "\n" + res["stderr"]).strip()
                m = _parse_public_score(out)
                if m is not None:
                    self._merge_metric(n, m)
                progressed = True
            if not progressed:
                return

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
        # Deduplicate by code to canonical, then pick.
        seen = {}
        for n in good:
            key = n["code"].strip()
            can = self._canon(n)
            # keep the canonical one with the longest metrics list
            if key not in seen or len(can["metrics"]) > len(seen[key]["metrics"]):
                seen[key] = can
        uniq = list(seen.values())

        def score(n):
            ms = n["metrics"] or [n["metric"]]
            m = sum(ms) / len(ms)
            if len(ms) >= 3:
                # Trust the mean once we have enough samples.
                return m
            if len(ms) < 2:
                return m - SINGLETON_PENALTY
            # Two samples: slight LCB-ish penalty based on observed std.
            s = _std(ms)
            return m - 0.5 * s / math.sqrt(len(ms))

        def key(n):
            return (score(n), len(n["metrics"] or [n["metric"]]))

        best = max(uniq, key=key)
        best = dict(best)
        ms = best.get("metrics") or [best["metric"]]
        best["metric"] = sum(ms) / len(ms)
        return best
