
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
    d = np.load("/pin/private_inputs.npz")
    mod = load_solution(sys.argv[1])
    X = np.vstack([d["X_train"], d["X_val"]]); y = np.concatenate([d["y_train"], d["y_val"]])
    p = mod.fit_predict(X, y, d["X_test"])
    json.dump({"pred": np.asarray(p, dtype=float).ravel().tolist()}, open(sys.argv[2], "w"))
