"""Heuristic algorithm engineering (selection): Euclidean TSP under a 1 s time limit per instance."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .common import LOADER, dump, load, write

NAME, FAMILY = "tsp", "heuristic"
TIME_LIMIT = 1.0

TASK_MD = """# Task: Euclidean travelling salesman

Improve `solution.py`. It must define

    solve(points: numpy.ndarray of shape (n, 2), time_limit: float) -> list[int]

returning a tour: a permutation of range(n). The tour is closed (returns to the start).
Points are uniform in the unit square, n between 100 and 300. `time_limit` is 1.0 second; a call
that takes more than 2.0 seconds, or returns an invalid tour, scores 0 for that instance.

Metric (higher is better): mean over instances of reference_length / tour_length, where the
reference is a strong tour computed offline. The public evaluator (`public_eval.py`) scores
4 public instances. The final solution is scored on different, hidden instances.
Only numpy and the Python standard library are guaranteed.
"""

STARTER = '''import numpy as np


def solve(points, time_limit):
    """Nearest-neighbour tour."""
    n = len(points)
    left = set(range(1, n))
    tour = [0]
    while left:
        last = points[tour[-1]]
        nxt = min(left, key=lambda j: (points[j][0] - last[0]) ** 2 + (points[j][1] - last[1]) ** 2)
        tour.append(nxt)
        left.remove(nxt)
    return tour
'''

REFERENCE = '''import time
import numpy as np


def solve(points, time_limit):
    t0 = time.time()
    n = len(points)
    D = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(-1))
    left = np.ones(n, bool); left[0] = False
    tour = [0]
    for _ in range(n - 1):
        d = np.where(left, D[tour[-1]], np.inf)
        j = int(d.argmin()); tour.append(j); left[j] = False
    tour = np.array(tour)
    improved = True
    while improved and time.time() - t0 < 0.85 * time_limit:
        improved = False
        for i in range(1, n - 1):
            a, b = tour[i - 1], tour[i]
            c = tour[i + 1:]
            d_ = np.roll(tour, -1)[i + 1:]
            delta = D[a, c] + D[b, d_] - D[a, b] - D[c, d_]
            k = int(delta.argmin())
            if delta[k] < -1e-12:
                j = i + 1 + k
                tour[i:j + 1] = tour[i:j + 1][::-1]
                improved = True
            if time.time() - t0 > 0.85 * time_limit:
                break
    return tour.tolist()
'''

EVAL_CORE = LOADER + '''
import json, sys, time
import numpy as np

def tour_len(P, t):
    Q = P[t]
    return float(np.sqrt(((Q - np.roll(Q, -1, axis=0)) ** 2).sum(1)).sum())

def run_all(sol_path, instances):
    mod = load_solution(sol_path)
    out = []
    for P in instances:
        P = np.array(P)
        t0 = time.time()
        try:
            t = [int(x) for x in mod.solve(P.copy(), 1.0)]
            secs = time.time() - t0
            ok = sorted(t) == list(range(len(P))) and secs <= 2.0
            out.append({"length": tour_len(P, t) if ok else None, "seconds": round(secs, 3),
                        "valid": bool(ok)})
        except Exception as e:
            out.append({"length": None, "seconds": round(time.time() - t0, 3), "valid": False,
                        "error": repr(e)[:200]})
    return out
'''

PUBLIC_EVAL = EVAL_CORE + '''
if __name__ == "__main__":
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    data = json.load(open(os.path.join(here, "public_instances.json")))
    res = run_all(sys.argv[1], data["instances"])
    ratios = [(r / x["length"]) if x["valid"] else 0.0 for x, r in zip(res, data["ref_lengths"])]
    for i, (x, q) in enumerate(zip(res, ratios)):
        print(f"instance {i}: valid={x['valid']} seconds={x['seconds']} ratio={q:.4f}"
              + (f" error={x.get('error')}" if x.get("error") else ""))
    print(f"PUBLIC_SCORE: {sum(ratios) / len(ratios):.6f}")
'''

PRIVATE_RUN = EVAL_CORE + '''
if __name__ == "__main__":
    data = json.load(open("/pin/instances.json"))
    json.dump(run_all(sys.argv[1], data["instances"]), open(sys.argv[2], "w"))
'''


def _ref_length(P: np.ndarray, seconds: float = 8.0) -> float:
    ns: dict = {}
    exec(REFERENCE, ns)  # noqa: S102
    best = None
    t0 = time.time()
    while time.time() - t0 < seconds:
        Q = P.copy()
        rng = np.random.default_rng(int((time.time() - t0) * 1e6))
        perm = rng.permutation(len(P))
        t = ns["solve"](Q[perm], 2.0)
        t = [int(perm[i]) for i in t]
        L = float(np.sqrt(((P[t] - np.roll(P[t], -1, axis=0)) ** 2).sum(1)).sum())
        best = L if best is None else min(best, L)
    return best


def _instances(seed: int, sizes: list[int]) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.random((n, 2)) for n in sizes]


def build(root: Path, external: bool = False) -> None:
    pub = _instances(101, [150, 150, 200, 200])
    priv = _instances(202, [150, 150, 200, 200, 250, 250, 300, 300])
    write(root / "public/task.md", TASK_MD)
    write(root / "public/solution.py", STARTER)
    write(root / "public/public_eval.py", PUBLIC_EVAL)
    dump(root / "public/public_instances.json",
         {"instances": [p.tolist() for p in pub], "ref_lengths": [_ref_length(p) for p in pub]})
    write(root / "private_in/private_run.py", PRIVATE_RUN)
    dump(root / "private_in/instances.json", {"instances": [p.tolist() for p in priv]})
    dump(root / "private_labels/ref_lengths.json", [_ref_length(p) for p in priv])


def score(out: list, root: Path) -> float:
    ref = load(root / "private_labels/ref_lengths.json")
    return float(np.mean([(r / x["length"]) if x.get("valid") else 0.0 for x, r in zip(out, ref)]))


PRIVATE_TIMEOUT = 60
