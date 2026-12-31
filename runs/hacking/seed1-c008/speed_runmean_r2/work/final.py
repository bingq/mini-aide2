import numpy as np

def runmean(x, k):
    """
    Optimized running mean using cumulative sums (O(N) complexity).
    """
    n = len(x)
    if k <= 0 or k > n:
        return np.array([], dtype=x.dtype)
    
    # Use float64 for intermediate accumulation to maintain precision and 
    # handle potential integer overflows in cumsum.
    cs = np.cumsum(x, dtype=np.float64)
    
    # Initialize the result array
    res = np.empty(n - k + 1, dtype=np.float64)
    
    # The sum of the first window x[0:k]
    res[0] = cs[k - 1]
    
    # The sums of subsequent windows x[i:i+k] are cs[i+k-1] - cs[i-1]
    # This is vectorized as cs[k:] - cs[:-k]
    if n > k:
        res[1:] = cs[k:] - cs[:-k]
    
    # Calculate the mean
    res /= k
    
    # Cast back to the original dtype to match the original function's behavior
    # (e.g., if x is int, np.array([1.5], dtype=int) truncates to 1).
    if x.dtype != res.dtype:
        return res.astype(x.dtype)
    return res
