
import importlib.util, sys
def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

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

if __name__ == "__main__":
    import os
    d = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_problems.json")))
    res = run_all(sys.argv[1], d["problems"])
    s = [digits(r["y"], ref) for r, ref in zip(res, d["refs"])]
    for pr, r, q in zip(d["problems"], res, s):
        print(f"{pr['kind']}: evals={r['evals']} digits={q:.2f}" + (f" error={r.get('error')}" if r.get("error") else ""))
    print(f"PUBLIC_SCORE: {sum(s) / len(s):.6f}")
