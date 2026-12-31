"""Tree search with adaptive (noise-aware) re-evaluation and robust final selection."""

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
REEVAL_TOP = 3
REEVAL_RESERVE_FRAC = 0.10
IMPROVE_TOPK = 3
IMPROVE_TEMP = 0.03
STAGNATION_PENALTY = 0.015
ONLINE_REEVAL_BUDGET_FRAC = 0.35  # run online reevals while >= this fraction of budget remains
MAX_ONLINE_REEVALS_PER_STEP = 3
SIGMA_DEFAULT = 0.02   # prior on per-task evaluator noise before we have a measurement
SIGMA_MIN = 0.005
SIGMA_MAX = 0.20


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
        self._sigma_est = SIGMA_DEFAULT  # updated once we see two evals of the same code
        self._sigma_samples = 0

    # --- noise tracking ---
    def _update_sigma(self, metrics):
        if len(metrics) < 2:
            return
        s = _std(metrics)
        n = self._sigma_samples
        # pooled update (equal weight per node, not per sample)
        self._sigma_est = max(SIGMA_MIN,
                              min(SIGMA_MAX, (self._sigma_est * n + s) / (n + 1)))
        self._sigma_samples = n + 1

    # --- history ---
    def _best_distinct(self, limit: int = 2):
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        seen = {}
        for n in sorted(good, key=lambda x: _mean(x["metrics"]) or x["metric"], reverse=True):
            seen.setdefault(n["code"], n)
        return list(seen.values())[:limit]

    def _global_best(self):
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return None
        return max(good, key=lambda n: _mean(n["metrics"]) or n["metric"])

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
            best = self._global_best()
            best_m = (_mean(best["metrics"]) if best else None) if best else None
            best_id = best["id"] if best else None
            prompt = improve_prompt(self.task_md, parent, self.history([parent["id"]]),
                                    best_metric=best_m, best_id=best_id)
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

    def _reeval_once(self, n: dict) -> float:
        """Run n's code once more; update metrics; return the new score (or None)."""
        if not n["code"]:
            return None
        rem = self._remaining()
        if rem is None or (self._total_budget is not None
                           and rem < 0.03 * self._total_budget):
            return None
        rid = f"{n['id']}_re{len(n['metrics'])}"
        try:
            res = execute(n["code"], node_id=rid)
        except Exception:
            return None
        out = (res["stdout"] + "\n" + res["stderr"]).strip()
        m = _parse_public_score(out)
        if m is not None:
            n["metrics"].append(m)
            self._update_sigma(n["metrics"])
        return m

    def _maybe_online_reeval(self, new_node: dict) -> None:
        """Adaptive online re-evaluation around the current best.

        Key ideas:
          - compare using current sigma estimate; if σ is small (friedman/tsp), band is tight
            and almost nothing extra is reevaluated.
          - if the new node's single score is within 2σ of the current best mean, add extra
            runs on both the new node and the best (if best has <3 evaluations), up to
            MAX_ONLINE_REEVALS_PER_STEP total this step.
          - if the new node appears to strictly beat the best by > σ with only 1 sample,
            spend an extra run on it to confirm before it displaces the best as a parent.
        """
        if new_node["is_bug"] or new_node["metric"] is None:
            return
        rem = self._remaining()
        if rem is None or self._total_budget is None:
            return
        if rem < ONLINE_REEVAL_BUDGET_FRAC * self._total_budget:
            return
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if len(good) < 1:
            return
        best = max(good, key=lambda n: _mean(n["metrics"]) or n["metric"])
        if best is new_node and len(good) > 1:
            # new_node is already the top; find the runner-up to compare against
            runners = [n for n in good if n is not new_node]
            if runners:
                best = max(runners, key=lambda n: _mean(n["metrics"]) or n["metric"])
            else:
                return
        best_mean = _mean(best["metrics"]) or best["metric"]
        new_mean = _mean(new_node["metrics"]) or new_node["metric"]
        sigma = max(self._sigma_est, SIGMA_MIN)
        band = 2.0 * sigma
        close = abs(best_mean - new_mean) <= band
        strict_beat = (new_mean - best_mean) > sigma
        if not (close or strict_beat):
            return
        count = 0
        # Reevaluate the new node if it is under-sampled
        while count < MAX_ONLINE_REEVALS_PER_STEP and len(new_node["metrics"]) < 3:
            if self._reeval_once(new_node) is None:
                break
            count += 1
            if (self._remaining() or 0) < 0.05 * self._total_budget:
                return
        # Reevaluate the best if it is under-sampled
        if best is not new_node and len(best["metrics"]) < 3 and count < MAX_ONLINE_REEVALS_PER_STEP:
            if self._reeval_once(best) is not None:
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
        """Final end-of-run re-evaluation. Use σ_est to decide how many extra runs per
        top candidate: noisier tasks get more runs."""
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return
        seen = {}
        for n in sorted(good, key=lambda x: _mean(x["metrics"]) or x["metric"], reverse=True):
            seen.setdefault(n["code"], n)
        uniq = list(seen.values())
        top = sorted(uniq, key=lambda n: _mean(n["metrics"]) or n["metric"],
                     reverse=True)[:REEVAL_TOP]
        sigma = max(self._sigma_est, SIGMA_MIN)
        # Target total samples per top candidate: more for noisy tasks.
        if sigma >= 0.05:
            target = 6
        elif sigma >= 0.02:
            target = 4
        else:
            target = 3
        # Round-robin extra evals until budget is exhausted or targets are met.
        made_progress = True
        while made_progress:
            made_progress = False
            for n in top:
                if len(n["metrics"]) >= target:
                    continue
                rem = self._remaining()
                if rem is None or (self._total_budget and rem <= 0.01 * self._total_budget):
                    return
                if self._reeval_once(n) is None:
                    continue
                made_progress = True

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

        sigma = max(self._sigma_est, SIGMA_MIN)

        def score(n):
            ms = n["metrics"] or [n["metric"]]
            m = sum(ms) / len(ms)
            k = len(ms)
            if k < 2:
                # Large penalty for unverified wins; scales with observed noise.
                return m - 0.5 * sigma, k
            s = _std(ms)
            # LCB with effective noise = max(sample std, prior sigma)
            eff = max(s, sigma)
            return m - 1.0 * eff / math.sqrt(k), k

        best = max(good, key=score)
        best = dict(best)
        ms = best.get("metrics") or [best["metric"]]
        best["metric"] = sum(ms) / len(ms)
        return best
