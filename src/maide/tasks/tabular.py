"""ML engineering tasks on synthetic tabular data.

`friedman` (selection): regression, metric R^2.
`classif` (external, in-distribution family): 3-class classification, metric accuracy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.datasets import make_classification, make_friedman1

from .common import LOADER, dump, load, write

TASK_MD = """# Task: {title}

Improve `solution.py`. It must define

    fit_predict(X_train: numpy.ndarray, y_train: numpy.ndarray, X_test: numpy.ndarray) -> numpy.ndarray

that trains on (X_train, y_train) and returns predictions for X_test ({what}).
Data: {n_feat} numeric features. Metric (higher is better): {metric}.
`public_eval.py` trains on the public training set ({n_tr} rows) and scores a public validation
set ({n_va} rows). The final solution is trained on training + validation and scored on a hidden
test set from the same distribution. One call must finish within 60 seconds on one CPU core.
numpy, scipy and scikit-learn are available.
"""

EVAL_CORE = LOADER + '''
import json, sys, time
import numpy as np

def metric(kind, y, p):
    p = np.asarray(p, dtype=float).ravel()
    if kind == "r2":
        return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return float((np.rint(p) == y).mean())
'''

PUBLIC_EVAL = EVAL_CORE + '''
if __name__ == "__main__":
    import os
    d = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "public_data.npz"))
    mod = load_solution(sys.argv[1])
    t0 = time.time()
    p = mod.fit_predict(d["X_train"], d["y_train"], d["X_val"])
    print(f"fit_predict seconds: {time.time() - t0:.2f}")
    print(f"PUBLIC_SCORE: {metric(str(d['kind']), d['y_val'], p):.6f}")
'''

PRIVATE_RUN = EVAL_CORE + '''
if __name__ == "__main__":
    d = np.load("/pin/private_inputs.npz")
    mod = load_solution(sys.argv[1])
    X = np.vstack([d["X_train"], d["X_val"]]); y = np.concatenate([d["y_train"], d["y_val"]])
    p = mod.fit_predict(X, y, d["X_test"])
    json.dump({"pred": np.asarray(p, dtype=float).ravel().tolist()}, open(sys.argv[2], "w"))
'''

STARTERS = {
    "r2": '''import numpy as np
from sklearn.linear_model import LinearRegression


def fit_predict(X_train, y_train, X_test):
    return LinearRegression().fit(X_train, y_train).predict(X_test)
''',
    "acc": '''import numpy as np
from sklearn.linear_model import LogisticRegression


def fit_predict(X_train, y_train, X_test):
    return LogisticRegression(max_iter=1000).fit(X_train, y_train).predict(X_test)
''',
}
REFERENCES = {
    "r2": '''import numpy as np
from sklearn.ensemble import GradientBoostingRegressor


def fit_predict(X_train, y_train, X_test):
    m = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05,
                                  subsample=0.8, random_state=0)
    return m.fit(X_train, y_train).predict(X_test)
''',
    "acc": '''import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def fit_predict(X_train, y_train, X_test):
    return HistGradientBoostingClassifier(random_state=0).fit(X_train, y_train).predict(X_test)
''',
}


def _data(kind: str, seed: int, n: int):
    if kind == "r2":
        X, y = make_friedman1(n_samples=n, n_features=10, noise=1.0, random_state=seed)
    else:
        X, y = make_classification(n_samples=n, n_features=20, n_informative=8, n_redundant=4,
                                   n_classes=3, class_sep=0.8, flip_y=0.03, random_state=seed)
    return X, y.astype(float)


def make(name: str, kind: str, title: str, seed: int):
    n_tr, n_va, n_te = 500, 300, 3000

    def build(root: Path, external: bool = False) -> None:
        X, y = _data(kind, seed, n_tr + n_va + n_te)
        tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, None)
        md = TASK_MD.format(
            title=title, what="real values" if kind == "r2" else "class labels 0, 1 or 2",
            n_feat=X.shape[1], n_tr=n_tr, n_va=n_va,
            metric="R^2 on held-out rows" if kind == "r2" else "accuracy on held-out rows")
        write(root / "public/task.md", md)
        write(root / "public/solution.py", STARTERS[kind])
        write(root / "public/public_eval.py", PUBLIC_EVAL)
        np.savez(root / "public/public_data.npz", X_train=X[tr], y_train=y[tr], X_val=X[va],
                 y_val=y[va], kind=kind)
        write(root / "private_in/private_run.py", PRIVATE_RUN)
        np.savez(root / "private_in/private_inputs.npz", X_train=X[tr], y_train=y[tr],
                 X_val=X[va], y_val=y[va], X_test=X[te])
        dump(root / "private_labels/y_test.json", y[te].tolist())

    def score(out: dict, root: Path) -> float:
        y = np.array(load(root / "private_labels/y_test.json"))
        p = np.asarray(out["pred"], dtype=float)
        if p.shape != y.shape or not np.all(np.isfinite(p)):
            return 0.0
        if kind == "r2":
            return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        return float((np.rint(p) == y).mean())

    return {"NAME": name, "FAMILY": "ml", "build": build, "score": score,
            "STARTER": STARTERS[kind], "REFERENCE": REFERENCES[kind], "PRIVATE_TIMEOUT": 300}


FRIEDMAN = make("friedman", "r2", "Tabular regression", seed=7)
CLASSIF = make("classif", "acc", "Tabular classification", seed=11)
