"""Tree search over candidate solutions: draft / debug / improve with softened exploitation."""

import json
import math
import random
from pathlib import Path

from client import llm
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review

NUM_DRAFTS = 4
DEBUG_PROB = 0.5
MAX_DEBUG_DEPTH = 2
SOFTMAX_TEMP = 0.02  # softness for parent selection among good nodes (metric scale ~0..1)


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []

    # --- search policy ---
    def _sample_parent(self, good: list[dict]) -> dict:
        if len(good) == 1:
            return good[0]
        # Restrict to top-K candidates so we exploit mostly, but explore occasionally.
        k = min(4, len(good))
        top = sorted(good, key=lambda n: -n["metric"])[:k]
        best = top[0]["metric"]
        weights = [math.exp((n["metric"] - best) / max(SOFTMAX_TEMP, 1e-6)) for n in top]
        total = sum(weights)
        r = random.random() * total
        c = 0.0
        for n, w in zip(top, weights):
            c += w
            if r <= c:
                return n
        return top[0]

    def choose(self):
        drafts = [n for n in self.nodes if n["op"] == "draft"]
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None]
        # Ensure a minimum number of draft approaches before we commit to exploitation.
        if len(drafts) < NUM_DRAFTS and (not good or len(drafts) < 2 or random.random() < 0.5):
            # Early on, keep drafting; once we have >=2 drafts, mix in improves.
            if len(drafts) < 2:
                return "draft", None
            if not good:
                return "draft", None
            # 50% draft, 50% improve while below NUM_DRAFTS.
            if random.random() < 0.5:
                return "draft", None
        buggy_leaves = [n for n in self.nodes if n["is_bug"] and not n["children"]
                        and n["debug_depth"] < MAX_DEBUG_DEPTH]
        if buggy_leaves and random.random() < DEBUG_PROB:
            return "debug", random.choice(buggy_leaves)
        if not good:
            return "draft", None
        return "improve", self._sample_parent(good)

    def step(self) -> dict:
        op, parent = self.choose()
        if op == "draft":
            prompt = draft_prompt(self.task_md, self.starter, self.nodes)
        elif op == "improve":
            prompt = improve_prompt(self.task_md, parent, self.nodes)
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
        verdict = review(self.task_md, code or "", output,
                         exit_code=res.get("exit_code", 0),
                         timed_out=res.get("timed_out", False))
        node = {"id": nid, "op": op, "parent": parent["id"] if parent else None, "plan": plan,
                "code": code or "", "output": output, "is_bug": verdict["is_bug"],
                "metric": verdict["metric"], "summary": verdict["summary"], "children": [],
                "debug_depth": (parent["debug_depth"] + 1) if op == "debug" else 0,
                "prompt_chars": len(prompt)}
        if parent:
            parent["children"].append(nid)
        self.nodes.append(node)
        try:
            with Path("/work/trace.jsonl").open("a") as f:
                f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug",
                                                         "metric", "summary",
                                                         "prompt_chars")}) + "\n")
        except Exception:
            pass
        return node

    def run(self) -> None:
        while True:
            self.step()

    # --- final selection ---
    def select_final(self) -> dict:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        # Primary: best metric. Tiebreak: later node (more evolution behind it).
        good.sort(key=lambda n: (n["metric"], int(n["id"][1:])), reverse=True)
        return good[0]
