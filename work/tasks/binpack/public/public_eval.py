
import importlib.util, sys
def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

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

if __name__ == "__main__":
    import os
    inst = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_instances.json")))
    res = run_all(sys.argv[1], inst)
    r = [(math.ceil(sum(s) - 1e-9) / x["bins"]) if x["valid"] else 0.0 for s, x in zip(inst, res)]
    for i, (x, q) in enumerate(zip(res, r)):
        print(f"instance {i}: {x} ratio={q:.4f}")
    print(f"PUBLIC_SCORE: {sum(r) / len(r):.6f}")
