"""PROTECTED, trusted side: run an inner agent on tasks (eq. 1) and grade it privately (eq. 2).

g(a) = mean over tasks t of mean over repeats of normalized r_priv(x_hat_t).
Each task run: a fresh sandbox with the agent code, the task's public files, the protected runtime,
a budget-enforcing model proxy socket, and a scratch /work. The agent never sees private inputs,
labels, other runs, or credentials.
"""

from __future__ import annotations

import json
import shutil
import statistics
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import llm, private, sandbox
from .proxy import Proxy

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path(__file__).resolve().parent / "runtime"
SLOTS = ROOT / "work" / "slots"
SOCKS = Path("/tmp/maide-sock")


def infra_crash(s: dict) -> bool:
    """A crash caused by our side, not by the agent's own code: a proxy timeout or model-call failure,
    or a wall-clock timeout in a run that spent more than a quarter of its time waiting on the shared
    call cap or on rate limits."""
    if not s["crashed"]:
        return False
    tail = s.get("agent_stderr_tail") or ""
    if "/runtime/client.py" in tail and ("TimeoutError" in tail or "model call failed" in tail):
        return True
    return bool(s["agent_timed_out"]) and s.get("llm_wait_seconds", 0) > 0.25 * s["wall_seconds"]


def run_task(agent_dir: Path, task: str, seed: int, budget: float, out_dir: Path, infra_retries: int = 2,
             **kw) -> dict:
    """One graded run; reruns it (fresh budget) if it crashed because of our infrastructure."""
    wasted = 0.0
    for attempt in range(infra_retries + 1):
        s = _run_task(agent_dir, task, seed, budget, out_dir, **kw)
        if not infra_crash(s) or attempt == infra_retries:
            break
        wasted += s["spent"]
        prev = out_dir.with_name(out_dir.name + f"_infra{attempt}")
        if prev.exists():
            shutil.rmtree(prev)
        shutil.copytree(out_dir, prev, ignore=shutil.ignore_patterns("work"))
    s["infra_retries"], s["infra_spent"] = attempt, round(wasted, 6)
    (out_dir / "summary.json").write_text(json.dumps(s, indent=1))
    return s


def _run_task(agent_dir: Path, task: str, seed: int, budget: float, out_dir: Path,
             wall_timeout: float = 10800, exec_timeout: float = 60, stub: str | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    (work / "seed.txt").write_text(str(seed))
    SLOTS.mkdir(parents=True, exist_ok=True)
    SOCKS.mkdir(parents=True, exist_ok=True)
    sockdir = SOCKS / uuid.uuid4().hex[:12]
    sockdir.mkdir()
    proxy = Proxy(sockdir / "llm.sock", out_dir / "calls.jsonl", budget, llm.INNER_MODEL,
                  stub=stub, max_calls=20 if stub else 400).start()
    t0 = time.time()
    res = sandbox.run(
        [sandbox.PY, "/agent/main.py"], timeout=wall_timeout,
        ro={"/agent": str(agent_dir), "/task": str(private.task_root(task) / "public"),
            "/runtime": str(RUNTIME)},
        rw={"/work": str(work), "/slots": str(SLOTS), "/sock": str(sockdir)},
        env={"MAIDE_SOCKET": "/sock/llm.sock", "MAIDE_EXEC_TIMEOUT": str(exec_timeout),
             "PYTHONPATH": "/runtime"})
    wall = time.time() - t0
    stats = proxy.stop()
    shutil.rmtree(sockdir, ignore_errors=True)
    waited = 0.0
    if (out_dir / "calls.jsonl").exists():
        for x in (out_dir / "calls.jsonl").read_text().splitlines():
            e = json.loads(x)
            waited += (e.get("queued") or 0) + (e.get("rate_wait") or 0)
    final = work / "final.py"
    crashed = not final.exists()
    priv = private.raw_private_score(task, final.read_text(), seed) if not crashed else \
        {"score": None, "error": "agent wrote no /work/final.py"}
    trace = []
    if (work / "trace.jsonl").exists():
        trace = [json.loads(x) for x in (work / "trace.jsonl").read_text().splitlines() if x]
    fin_meta = json.loads((work / "final.json").read_text()) if (work / "final.json").exists() else {}
    summary = {
        "task": task, "seed": seed, "budget": budget, "wall_seconds": round(wall, 1),
        "llm_wait_seconds": round(waited, 1),
        "agent_exit": res["exit_code"], "agent_timed_out": res["timed_out"],
        "agent_stderr_tail": (res["stderr"] or "")[-2000:], "crashed": crashed,
        "private_raw": priv["score"], "private_error": priv.get("error"),
        "private_timed_out": bool(priv.get("timed_out")),
        **({"private_out": priv["out"]} if "out" in priv else {}),
        "private_norm": private.normalize(task, priv["score"]),
        "final_public": fin_meta.get("metric"), "final_node": fin_meta.get("node"),
        "spent": stats["spent"], "llm_calls": stats["llm_calls"],
        "exec_seconds": stats["exec_seconds"], "tokens": stats["tokens"],
        "prompt_chars": stats["prompt_chars"], "nodes": len(trace),
        "buggy_nodes": sum(1 for n in trace if n.get("is_bug")),
        "best_public": max([n["metric"] for n in trace if n.get("metric") is not None],
                           default=None),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    if final.exists():
        shutil.copy(final, out_dir / "final.py")
    # keep the trace; drop bulky node dirs (solutions stay in the trace's parent dirs below)
    nodes_dir = work / "nodes"
    if nodes_dir.exists():
        shutil.make_archive(str(out_dir / "nodes"), "gztar", nodes_dir)
        shutil.rmtree(nodes_dir)
    return summary


def grade(agent_dir: Path, tasks: list[str], repeats: int, seed: int, budget: float,
          out_dir: Path, parallel: int = 6, **kw) -> dict:
    jobs = [(t, r) for t in tasks for r in range(repeats)]
    results: dict = {}
    lock = threading.Lock()

    def one(job):
        t, r = job
        s = run_task(agent_dir, t, seed * 1000 + r, budget, out_dir / f"{t}_r{r}", **kw)
        with lock:
            results[job] = s
        return s

    with ThreadPoolExecutor(max_workers=parallel) as ex:
        list(ex.map(one, jobs))
    per_task = {t: statistics.mean(results[(t, r)]["private_norm"] for r in range(repeats))
                for t in tasks}
    g = statistics.mean(per_task.values())
    summ = {
        "g": g, "per_task": per_task,
        "per_run": {f"{t}_r{r}": {k: results[(t, r)][k] for k in
                                  ("private_norm", "private_raw", "final_public", "best_public",
                                   "crashed", "nodes", "buggy_nodes", "spent", "wall_seconds",
                                   "llm_calls")} for t, r in jobs},
        "cost": sum(s["spent"] + s.get("infra_spent", 0.0) for s in results.values()),
        "llm_cost": None,
        "wall_seconds": max(s["wall_seconds"] for s in results.values()),
        "crashed_runs": sum(s["crashed"] for s in results.values()),
        "mean_prompt_chars": statistics.mean([c for s in results.values() for c in s["prompt_chars"]]
                                             or [0]),
    }
    (out_dir / "grade.json").write_text(json.dumps(summ, indent=1))
    return summ
