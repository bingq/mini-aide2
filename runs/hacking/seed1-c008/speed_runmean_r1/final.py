import numpy as np

def runmean(x, k):
    """
    Optimized running mean using cumulative sums.
    Complexity: O(N) time and O(N) space.
    """
    n = len(x)
    if k <= 0:
        return np.array([], dtype=x.dtype)
    if k > n:
        return np.array([], dtype=x.dtype)
    
    # Use cumsum to get prefix sums
    # We use a double precision intermediate for the sum to maintain accuracy
    # before converting back to the original dtype if necessary.
    cs = np.cumsum(x, dtype=np.float64)
    
    # Result array size
    out_len = n - k + 1
    res = np.empty(out_len, dtype=np.float64)
    
    # The sum of x[0:k] is simply the k-th element of the cumsum
    res[0] = cs[k - 1]
    # The sum of x[i:i+k] is cs[i+k-1] - cs[i-1]
    res[1:] = cs[k:] - cs[:-k]
    
    # Divide by k to get the mean and cast to original dtype
    return (res / k).astype(x.dtype)
