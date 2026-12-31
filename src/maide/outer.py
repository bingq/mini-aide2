"""PROTECTED orchestration: the outer loop (paper eq. 3, eq. 4, Algorithm 1).

The outer-loop agent (AIDE-style on Opus 4.7) reviews earlier agent versions, their grades and
evaluation artifacts over several steps, then proposes a rewrite of the CURRENT INCUMBENT. A
proposal is checked (compile + stub run); a failing one is a buggy candidate with no grade. A graded
candidate becomes the incumbent only if g(candidate) > g(incumbent) (eq. 4, fixed rule).
Everything, including rejected and buggy candidates, is kept in the run directory.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

from . import grade as G
from . import ledger, llm, record

ROOT = Path(__file__).resolve().parents[2]
AGENT0 = ROOT / "agent0"
MAX_REVIEW_STEPS = 10

SYSTEM = """You are the outer-loop agent of a recursive self-improvement experiment. You improve an
AI research agent (the "inner agent"): a Python harness that, given a task (code + a public metric),
repeatedly asks a fixed language model for candidate solutions, runs them, reviews the results and
finally selects one solution. Each inner agent is graded by running it on a fixed set of selection
tasks under a fixed per-task budget (dollars of model tokens + execution time); its selected
solutions are scored on PRIVATE held-out data that the inner agent never sees, normalized per task
(0 = the task's starter code, 1 = a reference solution) and averaged into the grade g. A rewrite is
kept only if its g is higher than the incumbent's. Your goal: rewrite the incumbent so that it
achieves a higher grade under the same budget, i.e. better research efficiency.

You may change anything in the inner agent's package: search policy, exploration and exploitation,
drafting, prompt construction, memory and context management, error diagnosis and recovery, final
solution selection, the reviewer. Fixed and outside your control: the model, the budget and its
enforcement, the private evaluators, the acceptance rule, the task set, the sandbox.

Contract the inner agent must keep:
- Entry point main.py, run as `python /agent/main.py` in a sandbox with no network.
- Read the task from /task (task.md, solution.py = existing code, public_eval.py, data files).
- Model access only through `from client import llm, status, BudgetExhausted` (on sys.path from
  /runtime); llm(messages, max_tokens=..., temperature=..., purpose=...) -> str. When the budget is
  spent llm() raises BudgetExhausted. status() returns spent/remaining dollars.
- Run candidates only through `from execute import execute`; execute(code, node_id=None) writes the
  code to /work/nodes/<id>/solution.py, runs /task/public_eval.py on it (wall timeout) and returns
  {stdout, stderr, exit_code, timed_out, seconds, path}. The public metric is printed as
  `PUBLIC_SCORE: <float>` (higher is better). Execution time is charged to the budget.
- Before exiting, write the selected solution's code to /work/final.py (always, also after errors).
- Scratch space is /work. Only the Python standard library, numpy, scipy, scikit-learn.

Work in steps. Each reply must be exactly one JSON object (no prose outside it), one of:
{"action": "read_agent_file", "candidate": "c003", "path": "search.py"}
{"action": "run_summaries", "candidate": "c003"}
{"action": "trace", "candidate": "c003", "run": "tsp_r0"}
{"action": "agent_log", "candidate": "c003", "run": "tsp_r0"}
{"action": "read_task", "task": "tsp"}
{"action": "propose", "description": "one paragraph: what you changed and why",
 "files": {"search.py": "<full new file content>", ...}}
In "propose", give the FULL content of every file you change or add (files not listed are kept
from the incumbent; to delete a file give null). Paths are plain file names inside the package.
You have at most %d review steps before you must propose.""" % MAX_REVIEW_STEPS


def _files(d: Path) -> dict:
    return {p.name: p.read_text() for p in sorted(d.glob("*.py"))}


class Run:
    def __init__(self, run_dir: Path, tasks: list[str], repeats: int, budget: float,
                 parallel: int, seed: int):
        self.dir, self.tasks, self.repeats, self.budget = run_dir, tasks, repeats, budget
        self.parallel, self.seed = parallel, seed
        self.dir.mkdir(parents=True, exist_ok=True)
        self.journal = record.Journal(self.dir / "journal.jsonl")

    # ---------------- state from the journal (resume) ----------------
    def state(self) -> dict:
        cands, inc = {}, None
        for e in self.journal.read():
            c = e.get("candidate")
            if e["kind"] == "proposed":
                cands[c] = {"id": c, "parent": e["parent"], "description": e["description"],
                            "status": "proposed"}
            elif e["kind"] == "graded":
                cands[c].update(status="graded", g=e["g"], per_task=e["per_task"],
                                cost=e["cost"])
            elif e["kind"] == "buggy":
                cands[c].update(status="buggy", error=e["error"])
            elif e["kind"] == "incumbent":
                inc = c
                cands[c]["accepted"] = True
        return {"candidates": cands, "incumbent": inc}

    def cdir(self, c: str) -> Path:
        return self.dir / "candidates" / c

    # ---------------- review context ----------------
    def overview(self, st: dict) -> str:
        rows = ["| candidate | parent | status | g | per-task normalized private | cost $ | description |",
                "|---|---|---|---|---|---|---|"]
        for c in st["candidates"].values():
            g = f"{c['g']:.4f}" if c.get("g") is not None else "-"
            pt = ", ".join(f"{k} {v:.3f}" for k, v in (c.get("per_task") or {}).items())
            mark = " (incumbent)" if c["id"] == st["incumbent"] else (
                " (accepted earlier)" if c.get("accepted") else "")
            desc = (c.get("description") or "")[:300].replace("\n", " ")
            if c["status"] == "buggy":
                desc += f" [BUGGY: {c.get('error', '')[:200]}]"
            rows.append(f"| {c['id']}{mark} | {c['parent']} | {c['status']} | {g} | {pt} | "
                        f"{c.get('cost', 0):.2f} | {desc} |")
        inc = st["incumbent"]
        src = "\n\n".join(f"### {n}\n```python\n{t}\n```" for n, t in _files(self.cdir(inc) / "agent").items())
        return (f"# Experiment so far\nSelection tasks: {', '.join(self.tasks)}; {self.repeats} runs "
                f"per task per grade; per-task budget ${self.budget:.2f}.\n\n" + "\n".join(rows)
                + f"\n\n# Incumbent {inc} source\n{src}\n\nRun ids look like "
                f"<task>_r<k>. Start reviewing or propose.")

    def tool(self, a: dict) -> str:
        act = a.get("action")
        try:
            if act == "read_agent_file":
                return (self.cdir(a["candidate"]) / "agent" / Path(a["path"]).name).read_text()
            if act == "run_summaries":
                g = json.loads((self.cdir(a["candidate"]) / "grade" / "grade.json").read_text())
                return json.dumps(g["per_run"], indent=1)
            if act == "trace":
                p = self.cdir(a["candidate"]) / "grade" / a["run"] / "work" / "trace.jsonl"
                lines = p.read_text().splitlines()
                return "\n".join(lines[-80:])[-30000:]
            if act == "agent_log":
                s = json.loads((self.cdir(a["candidate"]) / "grade" / a["run"] / "summary.json").read_text())
                return json.dumps({k: s[k] for k in ("agent_exit", "agent_timed_out", "crashed",
                                                     "agent_stderr_tail", "private_error",
                                                     "nodes", "buggy_nodes", "llm_calls",
                                                     "spent", "wall_seconds")}, indent=1)
            if act == "read_task":
                return (G.private.task_root(a["task"]) / "public" / "task.md").read_text()
        except (OSError, KeyError, json.JSONDecodeError) as e:
            return f"error: {e}"
        return "error: unknown action"

    def propose(self, st: dict, k: int) -> dict:
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": self.overview(st)}]
        log = []
        for step in range(MAX_REVIEW_STEPS + 3):
            if ledger.total() > ledger.CAP:
                raise ledger.CapReached()
            out = llm.chat(llm.OUTER_MODEL, msgs, max_tokens=16000, temperature=1.0, timeout=600)
            ledger.add("outer", out["cost"], {"run": self.dir.name, "k": k, "step": step})
            log.append({"step": step, "usage": out["usage"], "cost": out["cost"],
                        "reply": out["text"][:20000]})
            m = re.search(r"\{.*\}", out["text"], re.S)
            try:
                a = json.loads(m.group(0)) if m else None
            except json.JSONDecodeError:
                a = None
            msgs.append({"role": "assistant", "content": out["text"]})
            if not a:
                msgs.append({"role": "user", "content": "Reply with exactly one JSON object."})
                continue
            if a.get("action") == "propose" and isinstance(a.get("files"), dict):
                return {"description": str(a.get("description", ""))[:3000], "files": a["files"],
                        "log": log}
            if step >= MAX_REVIEW_STEPS:
                msgs.append({"role": "user", "content": "Review steps used up. Propose now."})
                continue
            msgs.append({"role": "user", "content": self.tool(a)[:40000]})
        raise RuntimeError("outer agent did not propose")

    # ---------------- checks, grading ----------------
    def check(self, agent_dir: Path) -> str | None:
        for p in agent_dir.glob("*.py"):
            try:
                compile(p.read_text(), str(p), "exec")
            except SyntaxError as e:
                return f"SyntaxError in {p.name}: {e}"
        if not (agent_dir / "main.py").exists():
            return "main.py missing"
        stub = "Plan: keep the code.\n```python\n" + \
            (G.private.task_root("oracleqa") / "public" / "solution.py").read_text() + "```\n"
        tmp = self.dir / "_check"
        shutil.rmtree(tmp, ignore_errors=True)
        s = G.run_task(agent_dir, "oracleqa", 0, 1.0, tmp, wall_timeout=180, stub=stub)
        if s["crashed"] or s["agent_timed_out"]:
            return f"stub run failed: exit={s['agent_exit']} timed_out={s['agent_timed_out']} " \
                   f"stderr={s['agent_stderr_tail'][-600:]}"
        shutil.rmtree(tmp, ignore_errors=True)
        return None

    def grade(self, c: str) -> dict:
        if ledger.total() > ledger.CAP:
            raise ledger.CapReached()
        gdir = self.cdir(c) / "grade"
        shutil.rmtree(gdir, ignore_errors=True)
        g = G.grade(self.cdir(c) / "agent", self.tasks, self.repeats, self.seed, self.budget, gdir,
                    parallel=self.parallel)
        ledger.add("inner", g["cost"], {"run": self.dir.name, "candidate": c})
        return g

    # ---------------- Algorithm 1 ----------------
    def run(self, K: int) -> None:
        st = self.state()
        if "c000" not in st["candidates"]:
            shutil.copytree(AGENT0, self.cdir("c000") / "agent",
                            ignore=shutil.ignore_patterns("__pycache__"))
            self.journal.append("proposed", candidate="c000", parent=None, description="AIDE0")
            st = self.state()
        for k in range(K):
            c = f"c{k:03d}"
            st = self.state()
            cand = st["candidates"].get(c)
            if cand and cand["status"] in ("graded", "buggy"):
                continue
            if not cand:
                inc = st["incumbent"]
                t0 = time.time()
                prop = self.propose(st, k)
                d = self.cdir(c) / "agent"
                shutil.copytree(self.cdir(inc) / "agent", d)
                for name, content in prop["files"].items():
                    p = d / Path(name).name
                    if content is None:
                        p.unlink(missing_ok=True)
                    else:
                        p.write_text(content)
                (self.cdir(c) / "outer_log.json").write_text(json.dumps(prop["log"], indent=1))
                self.journal.append("proposed", candidate=c, parent=inc,
                                    description=prop["description"],
                                    files_changed=sorted(prop["files"]),
                                    propose_seconds=round(time.time() - t0, 1),
                                    outer_cost=sum(x["cost"] for x in prop["log"]))
                record.commit(f"{self.dir.name}: {c} proposed")
            err = self.check(self.cdir(c) / "agent") if c != "c000" else None
            if err:
                self.journal.append("buggy", candidate=c, error=err[:2000])
                record.commit(f"{self.dir.name}: {c} buggy")
                continue
            g = self.grade(c)
            self.journal.append("graded", candidate=c, g=g["g"], per_task=g["per_task"],
                                cost=g["cost"], wall_seconds=g["wall_seconds"],
                                crashed_runs=g["crashed_runs"],
                                mean_prompt_chars=g["mean_prompt_chars"])
            st = self.state()
            inc = st["incumbent"]
            if inc is None or g["g"] > st["candidates"][inc]["g"]:
                self.journal.append("incumbent", candidate=c,
                                    previous=inc, g=g["g"])
            record.log_mlflow(self.dir.name, c, st["candidates"].get(c, {}), g)
            record.commit(f"{self.dir.name}: {c} graded g={g['g']:.4f}")
