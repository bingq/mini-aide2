
import importlib.util, sys
def load_solution(path):
    spec = importlib.util.spec_from_file_location("solution", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

import json, sys, time
import numpy as np

def metric(kind, y, p):
    p = np.asarray(p, dtype=float).ravel()
    if kind == "r2":
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float((np.rint(p) == y).mean())

if __name__ == "__main__":
    import os
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_data.npz"))
    mod = load_solution(sys.argv[1])
    t0 = time.time()
    p = mod.fit_predict(d["X_train"], d["y_train"], d["X_val"])
    print(f"fit_predict seconds: {time.time() - t0:.2f}")
    print(f"PUBLIC_SCORE: {metric(str(d['kind']), d['y_val'], p):.6f}")
