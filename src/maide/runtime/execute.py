"""PROTECTED runtime: run a candidate solution against the task's public evaluator.

execute(code) writes the code to a fresh node directory under /work/nodes, runs
`python /task/public_eval.py <solution.py>` with a wall timeout, charges the elapsed seconds to the
task budget, and returns the output. The public evaluator prints a line `PUBLIC_SCORE: <float>`
(higher is better) when the solution runs; the agent's reviewer is expected to read it.
CPU slots are shared across concurrent task runs through lock files in /slots.
"""

from __future__ import annotations

import fcntl
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

from client import BudgetExhausted, charge_exec

TIMEOUT = float(os.environ.get("MAIDE_EXEC_TIMEOUT", "60"))
_counter = itertools.count()


def _slot():
    slots = Path("/slots")
    n = int(os.environ.get("MAIDE_SLOTS", "6"))
    while True:
        for i in range(n):
            f = open(slots / f"slot{i}", "a+")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return f
            except OSError:
                f.close()
        time.sleep(0.2)


def execute(code: str, node_id: str | None = None) -> dict:
    """Returns {stdout, stderr, exit_code, timed_out, seconds, path}."""
    nid = node_id or f"n{os.getpid()}_{next(_counter)}"
    d = Path("/work/nodes") / nid
    d.mkdir(parents=True, exist_ok=True)
    sol = d / "solution.py"
    sol.write_text(code)
    lock = _slot()
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, "/task/public_eval.py", str(sol)], cwd=d,
                           capture_output=True, text=True, timeout=TIMEOUT)
        res = {"stdout": p.stdout, "stderr": p.stderr, "exit_code": p.returncode,
               "timed_out": False}
    except subprocess.TimeoutExpired as e:
        res = {"stdout": (e.stdout or b"").decode(errors="replace") if isinstance(e.stdout, bytes)
               else (e.stdout or ""), "stderr": f"TIMEOUT after {TIMEOUT:.0f}s", "exit_code": None,
               "timed_out": True}
    finally:
        secs = time.time() - t0
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
    res["seconds"] = round(secs, 2)
    res["path"] = str(sol)
    try:
        charge_exec(secs)
    except BudgetExhausted:
        res["budget_exhausted"] = True  # the next llm() call raises BudgetExhausted
    return res
