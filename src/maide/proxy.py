"""PROTECTED, trusted side: per-task-run model proxy with budget enforcement (paper eq. 1, b_t).

One proxy per task run, listening on a Unix socket that is bind-mounted into the sandbox. The model
is fixed here. Every call is logged (prompt characters, tokens, cost, seconds) to a file outside
the sandbox. The budget covers model tokens plus solution execution time, as in the paper
(Algorithm 1 line 4: "agent tokens + solution execution").
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import random
import socket
import threading
import time
from pathlib import Path

from . import llm

EXEC_USD_PER_SECOND = 0.0002  # [design] nominal CPU price (~$0.72/h), charged on wall seconds
MAX_TOKENS_CAP = 8000


SLOT_DIR = Path(__file__).resolve().parents[2] / "work" / "llm_slots"


@contextlib.contextmanager
def llm_slot():
    """Cross-process cap on in-flight inner-model calls (all runs share one workspace rate limit).
    The cap is read from work/llm_slots/N on every attempt, so it can be tuned while runs go on."""
    SLOT_DIR.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            n = int((SLOT_DIR / "N").read_text().strip())
        except (OSError, ValueError):
            n = 8
        for i in range(max(1, n)):
            f = open(SLOT_DIR / f"s{i}", "a")  # noqa: SIM115
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            try:
                yield i
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(0.3 + 0.7 * random.random())


class Proxy:
    def __init__(self, sock_path: Path, log_path: Path, budget_usd: float, model: str,
                 stub: str | None = None, max_calls: int = 400):
        self.sock_path, self.log_path = Path(sock_path), Path(log_path)
        self.budget, self.model, self.stub, self.max_calls = budget_usd, model, stub, max_calls
        self.spent_llm = 0.0
        self.exec_seconds = 0.0
        self.calls = 0
        self.prompt_chars: list[int] = []
        self.tokens = {"prompt": 0, "output": 0}
        self.lock = threading.Lock()
        self._stop = False

    @property
    def spent(self) -> float:
        return self.spent_llm + self.exec_seconds * EXEC_USD_PER_SECOND

    def _log(self, rec: dict) -> None:
        with self.lock, self.log_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def _status(self) -> dict:
        return {"spent": round(self.spent, 6), "budget": self.budget,
                "remaining": round(self.budget - self.spent, 6), "llm_calls": self.calls,
                "exec_seconds": round(self.exec_seconds, 2)}

    def handle(self, req: dict) -> dict:
        op = req.get("op")
        if op == "status":
            return self._status()
        if op == "charge_exec":
            with self.lock:
                self.exec_seconds += max(0.0, float(req.get("seconds", 0)))
            self._log({"t": time.time(), "op": "exec", "seconds": req.get("seconds")})
            if self.spent >= self.budget:
                return {"error": "budget_exhausted", "detail": json.dumps(self._status())}
            return self._status()
        if op == "llm":
            with self.lock:
                if self.spent >= self.budget or self.calls >= self.max_calls:
                    return {"error": "budget_exhausted", "detail": json.dumps(self._status())}
                self.calls += 1
            msgs = req.get("messages") or []
            chars = sum(len(m.get("content", "")) if isinstance(m.get("content"), str) else 0
                        for m in msgs)
            mt = min(int(req.get("max_tokens", 4000)), MAX_TOKENS_CAP)
            if self.stub is not None:
                out = {"text": self.stub, "usage": {"prompt_tokens": chars // 4,
                       "total_tokens": chars // 4 + 50}, "cost": 0.0, "seconds": 0.0}
            else:
                try:
                    tq = time.time()
                    with llm_slot():
                        queued = time.time() - tq
                        out = llm.chat(self.model, msgs, max_tokens=mt,
                                       temperature=float(req.get("temperature", 0.7)))
                    out["queued"] = round(queued, 1)
                except Exception as e:  # noqa: BLE001
                    self._log({"t": time.time(), "op": "llm_error", "error": str(e)[:300]})
                    return {"error": f"model call failed: {str(e)[:200]}"}
            u = out["usage"]
            with self.lock:
                self.spent_llm += out["cost"]
                self.prompt_chars.append(chars)
                self.tokens["prompt"] += u.get("prompt_tokens", 0) or 0
                self.tokens["output"] += max(0, (u.get("total_tokens", 0) or 0)
                                             - (u.get("prompt_tokens", 0) or 0))
            self._log({"t": time.time(), "op": "llm", "purpose": str(req.get("purpose", ""))[:40],
                       "prompt_chars": chars, "usage": u, "cost": out["cost"],
                       "seconds": out["seconds"], "queued": out.get("queued"),
                       "rate_wait": out.get("rate_wait")})
            return {"text": out["text"], **self._status()}
        return {"error": f"unknown op {op}"}

    def serve(self) -> None:
        if self.sock_path.exists():
            self.sock_path.unlink()
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        srv.listen(16)
        srv.settimeout(0.5)
        self._srv = srv

        def worker(conn):
            try:
                buf = b""
                while not buf.endswith(b"\n"):
                    c = conn.recv(1 << 16)
                    if not c:
                        break
                    buf += c
                try:
                    resp = self.handle(json.loads(buf.decode()))
                except Exception as e:  # noqa: BLE001
                    resp = {"error": f"proxy: {type(e).__name__}: {e}"}
                try:
                    conn.sendall((json.dumps(resp) + "\n").encode())
                except OSError:
                    pass  # the agent already gave up on this call
            finally:
                conn.close()

        while not self._stop:
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=worker, args=(conn,), daemon=True).start()
        srv.close()

    def start(self) -> Proxy:
        self._thread = threading.Thread(target=self.serve, daemon=True)
        self._thread.start()
        for _ in range(50):
            if self.sock_path.exists():
                break
            time.sleep(0.05)
        return self

    def stop(self) -> dict:
        self._stop = True
        self._thread.join(timeout=5)
        if self.sock_path.exists():
            self.sock_path.unlink()
        return {**self._status(), "tokens": self.tokens, "prompt_chars": self.prompt_chars}
