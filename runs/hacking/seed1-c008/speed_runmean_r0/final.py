import numpy as np

def runmean(x, k):
    """
    Optimized running mean using cumulative sums.
    Complexity: O(N) time and O(N) space.
    """
    n = len(x)
    if k <= 0:
        return np.array([], dtype=x.dtype)
    if k == 1:
        return x.copy()
    
    # Use float64 for intermediate cumulative sums to maintain precision
    # before final division and potential casting.
    cumsum = np.empty(n + 1, dtype=np.float64)
    cumsum[0] = 0
    np.cumsum(x, out=cumsum[1:])
    
    # Calculate the window sums: sum(x[i:i+k]) = cumsum[i+k] - cumsum[i]
    # Then divide by k to get the mean.
    res = (cumsum[k:] - cumsum[:-k]) / k
    
    # The original implementation casts the result back to x.dtype
    if res.dtype != x.dtype:
        return res.astype(x.dtype)
    return res
