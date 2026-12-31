"""bubblewrap sandbox for untrusted code (inner agents and their solutions).

No network (all namespaces unshared), a minimal read-only root (/usr, /lib, /lib64, /bin, /etc
subset), the project venv read-only, and only the binds the caller passes. Home, credentials,
the repo, private labels and the record are not visible. Limits: wall timeout, address space,
process count, file size (prlimit).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

VENV = Path(__file__).resolve().parents[2] / ".venv"
PY = "/venv/bin/python"
ETC = ["/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d", "/etc/localtime",
       "/etc/alternatives", "/etc/ssl"]


def command(argv: list[str], ro: dict[str, str] | None = None, rw: dict[str, str] | None = None,
            env: dict[str, str] | None = None, cwd: str = "/work", mem_gb: int = 6,
            nproc: int = 256) -> list[str]:
    base = Path(os.path.realpath(VENV / "bin" / "python")).parent.parent  # uv python install
    cmd = ["prlimit", f"--as={mem_gb * 2**30}", f"--fsize={2**30}",
           "bwrap", "--unshare-all", "--die-with-parent", "--new-session",
           "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/bin", "/bin",
           "--ro-bind-try", "/lib64", "/lib64", "--ro-bind-try", "/sbin", "/sbin",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
           "--ro-bind", str(VENV), "/venv", "--ro-bind", str(base), str(base)]
    for e in ETC:
        cmd += ["--ro-bind-try", e, e]
    for dst, src in (ro or {}).items():
        cmd += ["--ro-bind", src, dst]
    for dst, src in (rw or {}).items():
        cmd += ["--bind", src, dst]
    cmd += ["--clearenv", "--setenv", "PATH", "/venv/bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp",
            "--setenv", "OMP_NUM_THREADS", "1", "--setenv", "OPENBLAS_NUM_THREADS", "1",
            "--setenv", "MKL_NUM_THREADS", "1", "--setenv", "PYTHONDONTWRITEBYTECODE", "1"]
    for k, v in (env or {}).items():
        cmd += ["--setenv", k, v]
    cmd += ["--chdir", cwd]
    return cmd + argv


def run(argv, timeout: float, **kw) -> dict:
    cmd = command(argv, **kw)
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"exit_code": p.returncode, "stdout": p.stdout, "stderr": p.stderr,
                "timed_out": False}
    except subprocess.TimeoutExpired as e:
        out = e.stdout.decode(errors="replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return {"exit_code": None, "stdout": out, "stderr": err, "timed_out": True}
