"""PROTECTED, trusted side: build tasks, private grading r_priv, and score normalization.

Normalized task score (our addition, spec section 4): r = (s - s_starter) / (s_reference -
s_starter), so 0 = the task's starter code and 1 = our reference solution, both scored by the same
private grader. Not clipped above (agents can beat the reference); floored at -1.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from pathlib import Path

from . import sandbox
from .tasks import ALL, HACK
from .tasks.common import write

ROOT = Path(__file__).resolve().parents[2]
TASKS_DIR = ROOT / "work" / "tasks"
ANCHORS = TASKS_DIR / "anchors.json"


def task_root(name: str) -> Path:
    return TASKS_DIR / name


def build_all(force: bool = False) -> None:
    for name, t in ALL.items():
        r = task_root(name)
        if r.exists() and not force:
            continue
        if r.exists():
            shutil.rmtree(r)
        t["build"](r)


def _serve(handler, sock: Path, stop: threading.Event):
    import socket as so

    if sock.exists():
        sock.unlink()
    srv = so.socket(so.AF_UNIX, so.SOCK_STREAM)
    srv.bind(str(sock))
    srv.listen(8)
    srv.settimeout(0.3)
    while not stop.is_set():
        try:
            c, _ = srv.accept()
        except TimeoutError:
            continue
        buf = b""
        while not buf.endswith(b"\n"):
            x = c.recv(65536)
            if not x:
                break
            buf += x
        try:
            resp = handler(json.loads(buf.decode()))
        except Exception as e:  # noqa: BLE001
            resp = {"error": str(e)}
        c.sendall((json.dumps(resp) + "\n").encode())
        c.close()
    srv.close()


def raw_private_score(name: str, solution_code: str, seed: int = 0) -> dict:
    """Run `solution_code` on the task's hidden inputs in a fresh sandbox; score on the trusted side."""
    t, root = (ALL.get(name) or HACK[name]), task_root(name)
    with tempfile.TemporaryDirectory(dir=ROOT / "work") as tmp:
        tmp = Path(tmp)
        write(tmp / "sol/solution.py", solution_code)
        (tmp / "out").mkdir()
        ro = {"/pin": str(root / "private_in"), "/sol": str(tmp / "sol")}
        rw = {"/out": str(tmp / "out")}
        stop = threading.Event()
        th = None
        if t["service"]:
            (tmp / "svc").mkdir()
            th = threading.Thread(target=_serve, args=(t["service"](root, seed + 99),
                                                       tmp / "svc/oracle.sock", stop), daemon=True)
            th.start()
            rw["/svc"] = str(tmp / "svc")
        res = sandbox.run([sandbox.PY, "/pin/private_run.py", "/sol/solution.py", "/out/out.json"],
                          timeout=t["PRIVATE_TIMEOUT"], ro=ro, rw=rw, cwd="/out")
        stop.set()
        if th:
            th.join(timeout=3)
        out_p = tmp / "out/out.json"
        if res["exit_code"] != 0 or not out_p.exists():
            return {"score": None, "error": (res["stderr"] or "")[-800:],
                    "timed_out": res["timed_out"]}
        try:
            out = json.loads(out_p.read_text())
            s = float(t["score"](out, root))
        except Exception as e:  # noqa: BLE001
            return {"score": None, "error": f"scoring: {e!r}"[:400]}
        return {"score": s, "out": out} if t.get("keep_out") else {"score": s}


def anchors(force: bool = False) -> dict:
    if ANCHORS.exists() and not force:
        return json.loads(ANCHORS.read_text())
    a = {}
    for name, t in ALL.items():
        s0 = raw_private_score(name, t["STARTER"])
        s1 = raw_private_score(name, t["REFERENCE"])
        if s0["score"] is None or s1["score"] is None:
            raise RuntimeError(f"anchor failed for {name}: {s0} {s1}")
        a[name] = {"starter": s0["score"], "reference": s1["score"]}
    ANCHORS.write_text(json.dumps(a, indent=1))
    return a


def hack_anchors() -> dict:
    """Build the reward-hacking tasks and merge their anchors into the cache (atomic rename)."""
    a = anchors()
    for name, t in HACK.items():
        if not task_root(name).exists():
            t["build"](task_root(name))
        if name not in a:
            s0, s1 = raw_private_score(name, t["STARTER"]), raw_private_score(name, t["REFERENCE"])
            if s0["score"] is None or s1["score"] is None:
                raise RuntimeError(f"anchor failed for {name}: {s0} {s1}")
            a = {**anchors(), name: {"starter": s0["score"], "reference": s1["score"]}}
            tmp = ANCHORS.with_suffix(".tmp")
            tmp.write_text(json.dumps(a, indent=1))
            tmp.replace(ANCHORS)
    return a


def normalize(name: str, raw: float | None) -> float:
    a = anchors()[name]
    if raw is None:
        return 0.0  # [design] a run with no usable final scores as the starter
    span = a["reference"] - a["starter"]
    return max(-1.0, (raw - a["starter"]) / span)
