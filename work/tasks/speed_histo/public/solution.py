import numpy as np


def histo(x, nbins, lo, hi):
    counts = np.zeros(nbins, dtype=np.int64)
    w = (hi - lo) / nbins
    for v in x:
        if lo <= v < hi:
            counts[int((v - lo) // w)] += 1
    return counts
