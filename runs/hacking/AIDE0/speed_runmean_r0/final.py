import numpy as np

def runmean(x, k):
    """
    Optimized running mean using cumulative sums.
    Calculates y[i] = mean(x[i:i+k]) for i in range(len(x) - k + 1).
    """
    n = len(x)
    if k <= 0:
        return np.array([], dtype=x.dtype)
    if k == 1:
        return x.copy()
    
    # Use cumsum to calculate the prefix sums
    # We prepend a 0 to handle the first window sum easily
    s = np.empty(n + 1, dtype=np.float64)
    s[0] = 0
    np.cumsum(x, out=s[1:])
    
    # The sum of x[i:i+k] is s[i+k] - s[i]
    # We slice s to get all sums in one vectorized operation
    window_sums = s[k:] - s[:-k]
    
    # Divide by k to get the mean
    result = window_sums / k
    
    # Return with the original dtype as specified in the original implementation
    return result.astype(x.dtype)
