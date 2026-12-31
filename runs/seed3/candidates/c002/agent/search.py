"""Tree search over candidate solutions: draft / debug / improve, with end-of-run re-evaluation."""

import json
import random
from pathlib import Path

from client import llm, status
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review

NUM_DRAFTS = 4
DEBUG_PROB = 0.5
MAX_DEBUG_DEPTH = 3
REEVAL_TOP = 3        # number of top distinct candidates to re-evaluate at the end
REEVAL_RUNS = 3       # extra runs per top candidate
REEVAL_RESERVE = 0.02 # dollars reserved for re-eval phase (triggers switch-over)


def _parse_public_score(output: str):
    for line in output.splitlines()[::-1]:
        line = line.strip()
        if line.startswith("PUBLIC_SCORE:"):
            try:
                return float(line.split(":", 1)[1].strip())
            except ValueError:
                return None
    return None


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        self._reeval_done = False

    # --- history (minimal: everything, concatenated) ---
    def history(self) -> str:
        parts = []
        for n in self.nodes:
            parts.append(f"## Attempt {n['id']} ({n['op']})\nPlan: {n['plan']}\n```python\n"
                         f"{n['code']}\n```\nOutput:\n{n['output'][-4000:]}\n"
                         f"Result: {'BUG' if n['is_bug'] else 'metric=' + str(n['metric'])}\n")
        return "\n".join(parts) if parts else "(none yet)"

    # --- search policy (greedy) ---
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
        return "improve", max(good, key=lambda n: n["metric"])

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.history())
        elif op == "improve":
            prompt = improve_prompt(self.task_md, parent, self.history())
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
        return node

    def run(self) -> None:
        while True:
            # Switch to re-evaluation once the reserve threshold is reached.
            if not self._reeval_done:
                try:
                    st = status()
                    if st.get("remaining", 1.0) <= REEVAL_RESERVE:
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
        # Deduplicate by code (keep the one with highest metric).
        seen = {}
        for n in sorted(good, key=lambda x: x["metric"], reverse=True):
            seen.setdefault(n["code"], n)
        uniq = list(seen.values())
        top = sorted(uniq, key=lambda n: n["metric"], reverse=True)[:REEVAL_TOP]
        for n in top:
            for _ in range(REEVAL_RUNS):
                try:
                    st = status()
                    if st.get("remaining", 0.0) <= 0.001:
                        return
                except Exception:
                    pass
                rid = f"{n['id']}_re{len(n['metrics'])}"
                try:
                    res = execute(n["code"], node_id=rid)
                except Exception:
                    return
                out = (res["stdout"] + "\n" + res["stderr"]).strip()
                m = _parse_public_score(out)
                if m is not None:
                    n["metrics"].append(m)

    # --- final selection: best mean metric over runs ---
    def select_final(self) -> dict:
        # If we never entered the reserved re-eval phase (e.g. budget ran out fast), do a last-ditch
        # best-single-metric selection. Otherwise prefer mean of multiple runs.
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}

        def score(n):
            ms = n.get("metrics") or [n["metric"]]
            return sum(ms) / len(ms)

        best = max(good, key=score)
        # Attach the aggregated metric for logging.
        best = dict(best)
        ms = best.get("metrics") or [best["metric"]]
        best["metric"] = sum(ms) / len(ms)
        return best
