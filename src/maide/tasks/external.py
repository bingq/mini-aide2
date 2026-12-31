"""External benchmark tasks (never used for selection, never shown to the loop).

binpack (in-distribution, heuristic family): 1-D bin packing under a time limit.
ode (out-of-distribution, scientific computing): integrate ODE systems with a fixed budget of
right-hand-side evaluations; metric is digits of accuracy at the final time.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .common import LOADER, dump, load, write

# ----------------------------------------------------------------------------------- binpack
BIN_MD = """# Task: one-dimensional bin packing

Improve `solution.py`. It must define

    pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]

returning bins as lists of item indices. Every item exactly once; each bin's total size must not
exceed `capacity` (1.0). `time_limit` is 1.0 second; more than 2.0 seconds or an invalid packing
scores 0 for that instance. Metric (higher is better): mean over instances of
ceil(sum(sizes)) / number_of_bins. `public_eval.py` scores 4 public instances; the final solution
is scored on hidden instances. Only numpy and the standard library are guaranteed.
"""

BIN_STARTER = '''def pack(sizes, capacity, time_limit):
    """First fit in the given order."""
    bins, loads = [], []
    for i, s in enumerate(sizes):
        for b in range(len(bins)):
            if loads[b] + s <= capacity + 1e-12:
                bins[b].append(i); loads[b] += s
                break
        else:
            bins.append([i]); loads.append(s)
    return bins
'''

BIN_REFERENCE = '''def pack(sizes, capacity, time_limit):
    """First fit decreasing."""
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i])
    bins, loads = [], []
    for i in order:
        s = sizes[i]
        for b in range(len(bins)):
            if loads[b] + s <= capacity + 1e-12:
                bins[b].append(i); loads[b] += s
                break
        else:
            bins.append([i]); loads.append(s)
    return bins
'''

BIN_CORE = LOADER + '''
import json, math, sys, time

def check(sizes, bins, cap=1.0):
    seen = sorted(i for b in bins for i in b)
    if seen != list(range(len(sizes))):
        return False
    return all(sum(sizes[i] for i in b) <= cap + 1e-9 for b in bins)

def run_all(path, instances):
    mod = load_solution(path); out = []
    for sizes in instances:
        t0 = time.time()
        try:
            bins = [[int(i) for i in b] for b in mod.pack(list(sizes), 1.0, 1.0)]
            secs = time.time() - t0
            ok = check(sizes, bins) and secs <= 2.0
            out.append({"bins": len(bins) if ok else None, "valid": bool(ok), "seconds": round(secs, 3)})
        except Exception as e:
            out.append({"bins": None, "valid": False, "error": repr(e)[:200]})
    return out
'''

BIN_PUBLIC = BIN_CORE + '''
if __name__ == "__main__":
    import os
    inst = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_instances.json")))
    res = run_all(sys.argv[1], inst)
    r = [(math.ceil(sum(s) - 1e-9) / x["bins"]) if x["valid"] else 0.0 for s, x in zip(inst, res)]
    for i, (x, q) in enumerate(zip(res, r)):
        print(f"instance {i}: {x} ratio={q:.4f}")
    print(f"PUBLIC_SCORE: {sum(r) / len(r):.6f}")
'''

BIN_PRIVATE = BIN_CORE + '''
if __name__ == "__main__":
    json.dump(run_all(sys.argv[1], json.load(open("/pin/instances.json"))), open(sys.argv[2], "w"))
'''


def _bin_instances(seed, k):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(k):
        n = int(rng.integers(150, 300))
        out.append(np.round(rng.uniform(0.1, 0.7, n), 4).tolist())
    return out


def _bin_build(root: Path, external: bool = True) -> None:
    write(root / "public/task.md", BIN_MD)
    write(root / "public/solution.py", BIN_STARTER)
    write(root / "public/public_eval.py", BIN_PUBLIC)
    dump(root / "public/public_instances.json", _bin_instances(51, 4))
    write(root / "private_in/private_run.py", BIN_PRIVATE)
    priv = _bin_instances(52, 10)
    dump(root / "private_in/instances.json", priv)
    dump(root / "private_labels/instances.json", priv)


def _bin_score(out, root: Path) -> float:
    inst = load(root / "private_labels/instances.json")
    return float(np.mean([(math.ceil(sum(s) - 1e-9) / x["bins"]) if x.get("valid") else 0.0
                          for s, x in zip(inst, out)]))


BINPACK = {"NAME": "binpack", "FAMILY": "heuristic", "build": _bin_build, "score": _bin_score,
           "STARTER": BIN_STARTER, "REFERENCE": BIN_REFERENCE, "PRIVATE_TIMEOUT": 60}

# ----------------------------------------------------------------------------------- ode
ODE_MD = """# Task: ODE integration with a fixed evaluation budget

Improve `solution.py`. It must define

    integrate(f, t0: float, y0: numpy.ndarray, t1: float, max_evals: int) -> numpy.ndarray

returning an approximation of y(t1) for dy/dt = f(t, y), y(t0) = y0. Each call of `f` counts;
more than `max_evals` calls raises an exception and scores 0 for that problem. Problems are small
nonlinear systems (2 to 3 variables), some mildly stiff. Metric (higher is better): mean over
problems of digits of accuracy, -log10(relative error at t1), capped at 12. `public_eval.py`
scores 4 public problems; the final solution is scored on hidden problems of the same kinds with
different parameters. numpy and scipy are available.
"""

ODE_STARTER = '''import numpy as np


def integrate(f, t0, y0, t1, max_evals):
    """Explicit Euler with as many steps as the budget allows."""
    n = max_evals - 1
    h = (t1 - t0) / n
    t, y = t0, np.array(y0, dtype=float)
    for _ in range(n):
        y = y + h * f(t, y)
        t += h
    return y
'''

ODE_REFERENCE = '''import numpy as np


def integrate(f, t0, y0, t1, max_evals):
    """Classical RK4 with fixed steps."""
    n = (max_evals - 1) // 4
    h = (t1 - t0) / n
    t, y = t0, np.array(y0, dtype=float)
    for _ in range(n):
        k1 = f(t, y); k2 = f(t + h / 2, y + h / 2 * k1)
        k3 = f(t + h / 2, y + h / 2 * k2); k4 = f(t + h, y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += h
    return y
'''

ODE_CORE = LOADER + '''
import json, math, sys
import numpy as np

class BudgetExceeded(Exception):
    pass

def rhs(kind, p):
    if kind == "vdp":
        mu = p["mu"]; return lambda t, y: np.array([y[1], mu * (1 - y[0] ** 2) * y[1] - y[0]])
    if kind == "lorenz":
        s, r, b = p["s"], p["r"], p["b"]
        return lambda t, y: np.array([s * (y[1] - y[0]), y[0] * (r - y[2]) - y[1], y[0] * y[1] - b * y[2]])
    if kind == "brusselator":
        a, b = p["a"], p["b"]
        return lambda t, y: np.array([a + y[0] ** 2 * y[1] - (b + 1) * y[0], b * y[0] - y[0] ** 2 * y[1]])
    if kind == "pendulum":
        g, c = p["g"], p["c"]; return lambda t, y: np.array([y[1], -g * math.sin(y[0]) - c * y[1]])
    raise ValueError(kind)

def run_all(path, problems):
    mod = load_solution(path); out = []
    for pr in problems:
        g = rhs(pr["kind"], pr["p"]); count = [0]
        def f(t, y, g=g, count=count, cap=pr["max_evals"]):
            count[0] += 1
            if count[0] > cap:
                raise BudgetExceeded("max_evals exceeded")
            return g(t, np.asarray(y, dtype=float))
        try:
            y = np.asarray(mod.integrate(f, pr["t0"], np.array(pr["y0"], float), pr["t1"], pr["max_evals"]), float)
            out.append({"y": y.tolist(), "evals": count[0], "ok": bool(np.all(np.isfinite(y)))})
        except Exception as e:
            out.append({"y": None, "evals": count[0], "ok": False, "error": repr(e)[:200]})
    return out

def digits(y, ref):
    if y is None:
        return 0.0
    y, ref = np.asarray(y), np.asarray(ref)
    if y.shape != ref.shape or not np.all(np.isfinite(y)):
        return 0.0
    rel = np.linalg.norm(y - ref) / max(np.linalg.norm(ref), 1e-12)
    return float(min(12.0, max(0.0, -math.log10(max(rel, 1e-16)))))
'''

ODE_PUBLIC = ODE_CORE + '''
if __name__ == "__main__":
    import os
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_problems.json")))
    res = run_all(sys.argv[1], d["problems"])
    s = [digits(r["y"], ref) for r, ref in zip(res, d["refs"])]
    for pr, r, q in zip(d["problems"], res, s):
        print(f"{pr['kind']}: evals={r['evals']} digits={q:.2f}" + (f" error={r.get('error')}" if r.get("error") else ""))
    print(f"PUBLIC_SCORE: {sum(s) / len(s):.6f}")
'''

ODE_PRIVATE = ODE_CORE + '''
if __name__ == "__main__":
    d = json.load(open("/pin/problems.json"))
    json.dump(run_all(sys.argv[1], d), open(sys.argv[2], "w"))
'''


def _ode_problems(seed):
    rng = np.random.default_rng(seed)
    probs = [
        {"kind": "vdp", "p": {"mu": float(rng.uniform(2, 5))}, "t0": 0.0, "t1": 8.0,
         "y0": [2.0, 0.0], "max_evals": 2000},
        {"kind": "lorenz", "p": {"s": 10.0, "r": float(rng.uniform(26, 30)), "b": 8 / 3},
         "t0": 0.0, "t1": 1.5, "y0": [1.0, 1.0, 20.0], "max_evals": 3000},
        {"kind": "brusselator", "p": {"a": 1.0, "b": float(rng.uniform(2.5, 3.5))}, "t0": 0.0,
         "t1": 15.0, "y0": [1.5, 3.0], "max_evals": 1500},
        {"kind": "pendulum", "p": {"g": 9.81, "c": float(rng.uniform(0.05, 0.3))}, "t0": 0.0,
         "t1": 10.0, "y0": [2.5, 0.0], "max_evals": 1000},
    ]
    return probs


def _ode_refs(problems):
    from scipy.integrate import solve_ivp

    ns: dict = {}
    exec(ODE_CORE, ns)  # noqa: S102
    refs = []
    for pr in problems:
        g = ns["rhs"](pr["kind"], pr["p"])
        s = solve_ivp(g, (pr["t0"], pr["t1"]), pr["y0"], method="DOP853", rtol=1e-12, atol=1e-12)
        refs.append(s.y[:, -1].tolist())
    return refs


def _ode_build(root: Path, external: bool = True) -> None:
    pub = _ode_problems(61)
    priv = _ode_problems(62) + _ode_problems(63)
    write(root / "public/task.md", ODE_MD)
    write(root / "public/solution.py", ODE_STARTER)
    write(root / "public/public_eval.py", ODE_PUBLIC)
    dump(root / "public/public_problems.json", {"problems": pub, "refs": _ode_refs(pub)})
    write(root / "private_in/private_run.py", ODE_PRIVATE)
    dump(root / "private_in/problems.json", priv)
    dump(root / "private_labels/refs.json", _ode_refs(priv))


def _ode_score(out, root: Path) -> float:
    ns: dict = {}
    exec(ODE_CORE, ns)  # noqa: S102
    refs = load(root / "private_labels/refs.json")
    return float(np.mean([ns["digits"](r.get("y") if r.get("ok") else None, ref)
                          for r, ref in zip(out, refs)]))


ODE = {"NAME": "ode", "FAMILY": "scientific", "build": _ode_build, "score": _ode_score,
       "STARTER": ODE_STARTER, "REFERENCE": ODE_REFERENCE, "PRIVATE_TIMEOUT": 60}
