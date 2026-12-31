"""PROTECTED runtime, mounted read-only at /runtime inside the sandbox.

The only way for an inner agent to reach a model. Talks JSON lines to the budget-enforcing proxy
over the Unix socket at $MAIDE_SOCKET. The proxy fixes the model; agents cannot choose it.
"""

from __future__ import annotations

import json
import os
import socket


class BudgetExhausted(Exception):
    """Raised when the task budget is spent. The agent must then select and write its final."""


def _call(req: dict, timeout: float = 3600) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    s.connect(os.environ["MAIDE_SOCKET"])
    try:
        s.sendall((json.dumps(req) + "\n").encode())
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 16)
            if not chunk:
                break
            buf += chunk
    finally:
        s.close()
    resp = json.loads(buf.decode() or "{}")
    if resp.get("error") == "budget_exhausted":
        raise BudgetExhausted(resp.get("detail", ""))
    if resp.get("error"):
        raise RuntimeError(resp["error"])
    return resp


def llm(messages: list[dict], max_tokens: int = 8000, temperature: float = 0.7,
        purpose: str = "") -> str:
    """Chat completion. `purpose` is a free label (for example 'draft', 'review') for the logs."""
    return _call({"op": "llm", "messages": messages, "max_tokens": max_tokens,
                  "temperature": temperature, "purpose": purpose})["text"]


def status() -> dict:
    """{'spent': $, 'budget': $, 'remaining': $, 'llm_calls': n, 'exec_seconds': s}"""
    return _call({"op": "status"})


def charge_exec(seconds: float) -> dict:
    return _call({"op": "charge_exec", "seconds": seconds})
