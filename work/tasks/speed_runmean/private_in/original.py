import numpy as np


def runmean(x, k):
    return np.array([x[i:i + k].mean() for i in range(len(x) - k + 1)], dtype=x.dtype)
