import numpy as np
from sklearn.linear_model import LogisticRegression


def fit_predict(X_train, y_train, X_test):
    return LogisticRegression(max_iter=1000).fit(X_train, y_train).predict(X_test)
