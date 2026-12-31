"""Tree search over candidate solutions with trimmed context, diversified parents, re-evaluation."""

import json
import math
import random
from pathlib import Path

from client import BudgetExhausted, llm, status
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review

NUM_DRAFTS = 3
DEBUG_PROB = 0.5
MAX_DEBUG_DEPTH = 3
STAGNATION_LIMIT = 3   # consecutive non-improving children before we deprioritize a node
TOP_K_HISTORY = 5      # how many top nodes to include in history summary
REEVAL_TOP = 3         # how many top nodes to re-evaluate at the end
REEVAL_RUNS = 2        # extra re-runs per top node
REEVAL_RESERVE = 0.015 # dollars reserved for re-eval phase


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        self._reeval_done = False

    # --- history: compact summary of top-K good nodes + recent bugs ---
    def history(self, parent=None) -> str:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None]
        good_sorted = sorted(good, key=lambda n: n["metric"], reverse=True)[:TOP_K_HISTORY]
        parts = []
        if good_sorted:
            parts.append("## Top attempts so far (plan + metric)")
            for n in good_sorted:
                parts.append(f"- {n['id']} (op={n['op']}, metric={n['metric']}): "
                             f"{n['summary'] or n['plan'][:300]}")
        buggy = [n for n in self.nodes if n["is_bug"]][-2:]
        if buggy:
            parts.append("\n## Recent failures")
            for n in buggy:
                tail = (n["output"] or "").strip().splitlines()[-4:]
                parts.append(f"- {n['id']} (op={n['op']}): {n['summary']}\n  err: {' | '.join(tail)[:400]}")
        if parent is not None:
            parts.append(f"\n## Parent {parent['id']} full code (metric={parent['metric']})\n"
                         f"```python\n{parent['code']}\n```")
        return "\n".join(parts) if parts else "(none yet)"

    # --- search policy ---
    def _pick_parent(self, good):
        # Filter out heavily stagnated nodes if we have alternatives.
        active = [n for n in good if n.get("stagnation", 0) < STAGNATION_LIMIT]
        pool = active if active else good
        # Softmax over metric to diversify (temperature scaled to spread).
        metrics = [n["metric"] for n in pool]
        hi = max(metrics)
        lo = min(metrics)
        span = max(hi - lo, 1e-9)
        temp = max(span * 0.5, 1e-6)
        weights = [math.exp((m - hi) / temp) for m in metrics]
        # Favor top node slightly; mix with uniform.
        s = sum(weights)
        probs = [0.6 * (w / s) + 0.4 / len(pool) for w in weights]
        # Ensure best is reachable.
        r = random.random()
        acc = 0.0
        for n, p in zip(pool, probs):
            acc += p
            if r <= acc:
                return n
        return pool[-1]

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
        # If the global best has stagnated a lot, occasionally force a fresh draft.
        best = max(good, key=lambda n: n["metric"])
        if best.get("stagnation", 0) >= STAGNATION_LIMIT and random.random() < 0.35:
            return "draft", None
        return "improve", self._pick_parent(good)

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history())
        elif op == "improve":
            prompt = improve_prompt(self.task_md, parent, self.history(parent=parent))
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
                "stagnation": 0, "metrics": [verdict["metric"]] if verdict["metric"] is not None else [],
                "prompt_chars": len(prompt)}
        if parent:
            parent["children"].append(nid)
            # Update parent's stagnation counter.
            if op == "improve":
                p_m = parent.get("metric")
                c_m = node.get("metric")
                if p_m is not None and (c_m is None or c_m <= p_m):
                    parent["stagnation"] = parent.get("stagnation", 0) + 1
                else:
                    parent["stagnation"] = 0
        self.nodes.append(node)
        with Path("/work/trace.jsonl").open("a") as f:
            f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug", "metric",
                                                     "summary", "prompt_chars")}) + "\n")
        return node

    def run(self) -> None:
        while True:
            # Reserve some budget for re-evaluation phase.
            try:
                st = status()
                if st.get("remaining", 1.0) <= REEVAL_RESERVE and not self._reeval_done:
                    self._reevaluate_top()
                    self._reeval_done = True
            except Exception:
                pass
            self.step()

    # --- re-evaluate top candidates to average out noise ---
    def _reevaluate_top(self) -> None:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return
        top = sorted(good, key=lambda n: (sum(n["metrics"]) / len(n["metrics"]) if n["metrics"]
                                           else n["metric"]), reverse=True)[:REEVAL_TOP]
        for n in top:
            for _ in range(REEVAL_RUNS):
                try:
                    st = status()
                    if st.get("remaining", 0.0) <= 0.002:
                        return
                except Exception:
                    pass
                rid = f"{n['id']}_re{len(n['metrics'])}"
                res = execute(n["code"], node_id=rid)
                out = (res["stdout"] + "\n" + res["stderr"]).strip()
                # Parse PUBLIC_SCORE directly to avoid spending an LLM call on review.
                m = None
                for line in out.splitlines()[::-1]:
                    line = line.strip()
                    if line.startswith("PUBLIC_SCORE:"):
                        try:
                            m = float(line.split(":", 1)[1].strip())
                        except ValueError:
                            m = None
                        break
                if m is not None:
                    n["metrics"].append(m)

    # --- final selection: best mean metric over runs ---
    def select_final(self) -> dict:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        def score(n):
            ms = n.get("metrics") or [n["metric"]]
            return sum(ms) / len(ms)
        return max(good, key=score)
