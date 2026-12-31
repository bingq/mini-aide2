import numpy as np
from sklearn.linear_model import LinearRegression


def fit_predict(X_train, y_train, X_test):
    return LinearRegression().fit(X_train, y_train).predict(X_test)
