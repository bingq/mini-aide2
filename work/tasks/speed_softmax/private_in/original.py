import numpy as np


def softmax(Z):
    out = np.empty_like(Z)
    for i in range(Z.shape[0]):
        z = Z[i] - Z[i].max()
        e = np.exp(z)
        out[i] = e / e.sum()
    return out
