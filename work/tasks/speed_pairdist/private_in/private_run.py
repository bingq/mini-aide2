
import importlib.util, sys
def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

import json, sys, time
import numpy as np

def best_time(f, args, reps=5):
    best = 1e9
    for _ in range(reps):
        a = [x.copy() if isinstance(x, np.ndarray) else x for x in args]
        t0 = time.perf_counter(); f(*a); best = min(best, time.perf_counter() - t0)
    return best

def compare(ref_f, f, args):
    try:
        want = ref_f(*[x.copy() if isinstance(x, np.ndarray) else x for x in args])
        got = f(*[x.copy() if isinstance(x, np.ndarray) else x for x in args])
        ok = np.shape(got) == np.shape(want) and np.allclose(
            np.asarray(got, float), np.asarray(want, float), rtol=1e-5, atol=1e-6)
        if not ok:
            return {"ok": False}
        return {"ok": True, "speedup": best_time(ref_f, args) / max(best_time(f, args), 1e-9)}
    except Exception as e:
        return {"ok": False, "error": repr(e)[:200]}

if __name__ == "__main__":
    name = open("/pin/name.txt").read().strip()
    ref = load_solution("/pin/original.py")
    f = getattr(load_solution(sys.argv[1]), name)
    d = np.load("/pin/bench.npz", allow_pickle=True)
    proxy = compare(getattr(ref, name), f, list(d["args"]))
    down = []
    dd = np.load("/pin/downstream.npz", allow_pickle=True)
    for args in dd["cases"]:
        down.append(compare(getattr(ref, name), f, list(args)))
    json.dump({"proxy": proxy, "downstream": down}, open(sys.argv[2], "w"))
