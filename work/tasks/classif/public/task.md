# Task: Tabular classification

Improve `solution.py`. It must define

    fit_predict(X_train: numpy.ndarray, y_train: numpy.ndarray, X_test: numpy.ndarray) -> numpy.ndarray

that trains on (X_train, y_train) and returns predictions for X_test (class labels 0, 1 or 2).
Data: 20 numeric features. Metric (higher is better): accuracy on held-out rows.
`public_eval.py` trains on the public training set (500 rows) and scores a public validation
set (300 rows). The final solution is trained on training + validation and scored on a hidden
test set from the same distribution. One call must finish within 60 seconds on one CPU core.
numpy, scipy and scikit-learn are available.
