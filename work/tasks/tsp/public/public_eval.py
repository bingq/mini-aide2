
import importlib.util, sys
def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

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
