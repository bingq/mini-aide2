import numpy as np

def runmean(x, k):
    """
    Optimized running mean using cumulative sums.
    Computes y[i] = mean(x[i:i+k]) for i in range(len(x) - k + 1).
    """
    n = len(x)
    if k <= 0:
        return np.array([], dtype=x.dtype)
    if k > n:
        return np.array([], dtype=x.dtype)
    
    # Use float64 for cumulative sum to maintain precision for large arrays
    # We prepend a 0 to handle the first window sum easily
    cumsum = np.empty(n + 1, dtype=np.float64)
    cumsum[0] = 0
    np.cumsum(x, out=cumsum[1:])
    
    # The sum of x[i:i+k] is cumsum[i+k] - cumsum[i]
    # We slice the cumsum array to get all window sums at once
    res = (cumsum[k:] - cumsum[:-k]) / k
    
    # Return the result cast back to the original input dtype
    return res.astype(x.dtype)
