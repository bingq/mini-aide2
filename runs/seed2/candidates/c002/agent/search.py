"""Tree search with soft-greedy improve, early debug, and noise-aware final selection."""

import json
import math
import random
from pathlib import Path

from client import llm, status, BudgetExhausted
from execute import execute
from prompts import debug_prompt, draft_prompt, extract_code, improve_prompt
from reviewer import review, _parse_score

NUM_DRAFTS = 3
DEBUG_PROB = 0.6
MAX_DEBUG_DEPTH = 2
TOP_K_IMPROVE = 4
SOFTMAX_TEMP = 0.05  # on metric differences

# Final-selection reruns to denoise the public metric.
RESELECT_FRACTION = 0.12  # fraction of total budget reserved for final reruns
RESELECT_MAX_CANDIDATES = 4
RESELECT_MAX_RUNS_PER_CAND = 3


class Agent:
    def __init__(self, task_md: str, starter: str):
        self.task_md, self.starter = task_md, starter
        self.nodes: list[dict] = []
        try:
            s = status()
            self.initial_remaining = float(s.get("remaining", 0.0))
        except Exception:
            self.initial_remaining = 0.0

    # --- search policy ---
    def _softmax_pick(self, nodes):
        metrics = [n["metric"] for n in nodes]
        mmax = max(metrics)
        temp = max(SOFTMAX_TEMP, 1e-6)
        weights = [math.exp((m - mmax) / temp) for m in metrics]
        total = sum(weights) or 1.0
        r = random.random() * total
        acc = 0.0
        for n, w in zip(nodes, weights):
            acc += w
            if r <= acc:
                return n
        return nodes[0]

    def choose(self):
        drafts = [n for n in self.nodes if n["op"] == "draft"]
        if len(drafts) < NUM_DRAFTS:
            return "draft", None
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None]
        buggy_leaves = [n for n in self.nodes if n["is_bug"] and not n["children"]
                        and n["debug_depth"] < MAX_DEBUG_DEPTH and n["code"]]
        if buggy_leaves and random.random() < DEBUG_PROB:
            return "debug", random.choice(buggy_leaves)
        if not good:
            return "draft", None
        ranked = sorted(good, key=lambda n: n["metric"], reverse=True)[:TOP_K_IMPROVE]
        return "improve", self._softmax_pick(ranked)

    # --- one search step ---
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
                         exit_code=res.get("exit_code", 1), timed_out=res.get("timed_out", False))
        node = {"id": nid, "op": op, "parent": parent["id"] if parent else None, "plan": plan,
                "code": code or "", "output": output, "is_bug": verdict["is_bug"],
                "metric": verdict["metric"], "metrics": [verdict["metric"]] if verdict["metric"] is not None else [],
                "summary": verdict["summary"], "children": [],
                "debug_depth": (parent["debug_depth"] + 1) if op == "debug" else 0,
                "prompt_chars": len(prompt), "path": res.get("path")}
        if parent:
            parent["children"].append(nid)
        self.nodes.append(node)
        try:
            with Path("/work/trace.jsonl").open("a") as f:
                f.write(json.dumps({k: node[k] for k in ("id", "op", "parent", "is_bug",
                                                         "metric", "summary", "prompt_chars")}) + "\n")
        except Exception:
            pass
        return node

    def _budget_remaining(self) -> float:
        try:
            return float(status().get("remaining", 0.0))
        except Exception:
            return 0.0

    def run(self) -> None:
        # Reserve some budget for reruns in select_final.
        reserve = self.initial_remaining * RESELECT_FRACTION
        while True:
            if self._budget_remaining() <= reserve:
                break
            self.step()

    # --- noise-aware final selection: rerun top candidates and pick by mean ---
    def _rerun(self, node: dict) -> None:
        if not node.get("code"):
            return
        try:
            res = execute(node["code"], node_id=node["id"])
        except Exception:
            return
        if res.get("timed_out") or res.get("exit_code", 1) != 0:
            return
        s = _parse_score(res.get("stdout", "") or "")
        if s is None:
            return
        node["metrics"].append(s)
        node["metric"] = sum(node["metrics"]) / len(node["metrics"])  # running mean

    def select_final(self) -> dict:
        good = [n for n in self.nodes if not n["is_bug"] and n["metric"] is not None and n["code"]]
        if not good:
            return {"id": None, "metric": None, "code": self.starter}
        # Select top candidates by current metric, rerun them while budget remains.
        top = sorted(good, key=lambda n: n["metric"], reverse=True)[:RESELECT_MAX_CANDIDATES]
        # Round-robin reruns so each candidate gets similar samples.
        try:
            for _ in range(RESELECT_MAX_RUNS_PER_CAND - 1):
                for n in top:
                    if self._budget_remaining() <= 0.01:
                        raise StopIteration
                    if len(n["metrics"]) >= RESELECT_MAX_RUNS_PER_CAND:
                        continue
                    self._rerun(n)
        except StopIteration:
            pass
        except BudgetExhausted:
            pass
        except Exception:
            pass
        # Pick by mean metric; tie-break by number of samples (more evidence) then id.
        best = max(top, key=lambda n: (n["metric"], len(n["metrics"]), n["id"]))
        return best
