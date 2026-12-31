"""PROTECTED: experiment-wide spending ledger and the operator's hard cap ($250, TASKS.md #2).

CAP is checked before every outer-loop model call and before every grade. It stops short of $250
to leave room for the grade in flight.
"""

from __future__ import annotations

import fcntl
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "record" / "ledger.jsonl"
HARD_CAP = 250.0
CAP = 235.0


class CapReached(Exception):
    pass


def add(kind: str, usd: float, meta: dict | None = None) -> None:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    with PATH.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps({"t": time.time(), "kind": kind, "usd": round(usd, 6),
                            **(meta or {})}) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def total() -> float:
    if not PATH.exists():
        return 0.0
    return sum(json.loads(x)["usd"] for x in PATH.read_text().splitlines() if x.strip())
