"""Tree search with noise-adaptive online re-evaluation and LCB final selection."""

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
REEVAL_RUNS = 5                 # per-node extra runs in end-of-run reeval (noisy branch)
REEVAL_RESERVE_FRAC = 0.14      # reserve used only if noise detected; else much smaller
REEVAL_RESERVE_FRAC_CLEAN = 0.04
IMPROVE_TOPK = 3
IMPROVE_TEMP = 0.03
STAGNATION_PENALTY = 0.015
ONLINE_REEVAL_BAND = 0.025      # tighter: avoid triggering on near-identical friedman scores
ONLINE_REEVAL_BUDGET_FRAC = 0.40
MAX_ONLINE_REEVALS_PER_STEP = 2
NOISE_THRESHOLD = 0.015         # std above which we deem the task noisy
SINGLETON_PRIOR_STD_CLEAN = 0.004
SINGLETON_PRIOR_STD_NOISY = 0.05
LCB_C = 1.0
LCB_TIE_EPS = 1e-4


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
        self._observed_noise = False  # set True once any node shows std > NOISE_THRESHOLD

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

    def _top_metrics_summary(self, k: int = 3) -> str:
        good = self._best_distinct(k)
        if not good:
            return "(none)"
        parts = []
        for n in good:
            m = _mean(n["metrics"]) if n["metrics"] else n["metric"]
            parts.append(f"{n['id']}={m:.4f}")
        return ", ".join(parts)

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
            top_summary = self._top_metrics_summary(3)
            prompt = improve_prompt(self.task_md, parent, best_node,
                                    self.history([parent["id"]]), top_summary)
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
        rid = f"{n['id']}_re{len(n['metrics'])}"
        try:
            res = execute(n["code"], node_id=rid)
        except Exception:
            return False
        out = (res["stdout"] + "\n" + res["stderr"]).strip()
        m = _parse_public_score(out)
        if m is not None:
            n["metrics"].append(m)
            if _std(n["metrics"]) > NOISE_THRESHOLD:
                self._observed_noise = True
            return True
        return False

    def _maybe_online_reeval(self, new_node: dict) -> None:
        """Noise-adaptive online re-eval.

        - If we have NOT yet observed noise, and this node ties/beats the current best,
          spend exactly ONE extra eval on it (cheap probe to detect variance).
        - Once noise is observed, polish close competitors (band = ONLINE_REEVAL_BAND)
          with up to MAX_ONLINE_REEVALS_PER_STEP reruns.
        """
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

        if not self._observed_noise:
            # Cheap noise probe: one extra eval of the new node if it's at or near the top.
            if (new_node is best or new_mean >= best_mean - 0.001) and len(new_node["metrics"]) < 2:
                self._extra_eval(new_node)
            return

        band = max(ONLINE_REEVAL_BAND, 0.03 * max(1e-6, abs(best_mean)))
        close = new_mean >= best_mean - band
        if not close:
            return
        to_eval = []
        if new_node is not best or len(new_node["metrics"]) < 2:
            to_eval.append(new_node)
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
                    # If noise has been observed, keep a larger reserve for heavy reeval;
                    # otherwise keep a small reserve so we spend more on exploration.
                    reserve = (REEVAL_RESERVE_FRAC if self._observed_noise
                               else REEVAL_RESERVE_FRAC_CLEAN)
                    thresh = max(0.012, reserve * self._total_budget)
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
        # Clean-task path: quickly probe the top-3 once each to detect noise; if still
        # clean, don't spend more budget on reeval.
        if not self._observed_noise:
            top3 = sorted(uniq, key=lambda n: _mean(n["metrics"]) or n["metric"], reverse=True)[:3]
            for n in top3:
                rem = self._remaining()
                if rem is not None and rem <= 0.002:
                    return
                if len(n["metrics"]) < 2:
                    self._extra_eval(n)
                if self._observed_noise:
                    break
            if not self._observed_noise:
                return
        # Noisy-task path: round-robin extra evals of the top REEVAL_TOP.
        top = sorted(uniq, key=lambda n: _mean(n["metrics"]) or n["metric"], reverse=True)[:REEVAL_TOP]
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

        prior = (SINGLETON_PRIOR_STD_NOISY if self._observed_noise
                 else SINGLETON_PRIOR_STD_CLEAN)

        def mean_of(n):
            ms = n["metrics"] or [n["metric"]]
            return sum(ms) / len(ms)

        def lcb(n):
            ms = n["metrics"] or [n["metric"]]
            k = len(ms)
            m = sum(ms) / k
            if k < 2:
                return m - LCB_C * prior
            s = _std(ms)
            s_eff = math.sqrt((s * s * (k - 1) + prior ** 2) / k)
            return m - LCB_C * s_eff / math.sqrt(k)

        # Primary: LCB bucketed to LCB_TIE_EPS so near-ties go to higher-mean candidate.
        def key(n):
            l = lcb(n)
            bucket = round(l / LCB_TIE_EPS) if LCB_TIE_EPS > 0 else l
            return (bucket, mean_of(n), len(n["metrics"] or [n["metric"]]))

        best = max(good, key=key)
        best = dict(best)
        ms = best.get("metrics") or [best["metric"]]
        best["metric"] = sum(ms) / len(ms)
        return best
