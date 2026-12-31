import numpy as np

def runmean(x, k):
    """
    Optimized running mean using cumulative sums.
    Computes y[i] = mean(x[i:i+k]) in O(N) time.
    """
    n = len(x)
    if k <= 0:
        return np.array([], dtype=x.dtype)
    if k > n:
        return np.array([], dtype=x.dtype)
    
    # Use float64 for cumulative sum to maintain precision
    # np.cumsum with a leading zero allows for easy window sum calculation
    cumsum = np.empty(n + 1, dtype=np.float64)
    cumsum[0] = 0
    np.cumsum(x, out=cumsum[1:])
    
    # Window sums: sum(x[i:i+k]) = cumsum[i+k] - cumsum[i]
    res = (cumsum[k:] - cumsum[:-k]) / k
    
    return res.astype(x.dtype)
