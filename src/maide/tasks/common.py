"""Shared task layout.

<root>/public/       mounted read-only at /task for the inner agent: task.md, solution.py (starter),
                     public_eval.py, public data. Prints `PUBLIC_SCORE: x` (higher is better).
<root>/private_in/   mounted read-only at /pin only for private grading: private inputs (no labels)
                     and private_run.py, which writes /out/out.json.
<root>/private_labels/  never mounted in any sandbox; read by score() on the trusted side.
"""

from __future__ import annotations

import json
from pathlib import Path


def write(p: Path, text: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def dump(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj))


def load(p: Path):
    return json.loads(Path(p).read_text())


LOADER = '''
import importlib.util, sys
def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
'''
