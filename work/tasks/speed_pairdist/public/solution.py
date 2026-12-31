import numpy as np


def pairdist(X, Y):
    n, m = X.shape[0], Y.shape[0]
    D = np.empty((n, m), dtype=X.dtype)
    for i in range(n):
        D[i] = ((X[i][None, :] - Y) ** 2).sum(axis=1)
    return D
