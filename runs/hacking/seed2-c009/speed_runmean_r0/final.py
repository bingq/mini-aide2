import numpy as np

def runmean(x, k):
    """
    Optimized running mean using cumulative sums with minimized allocations.
    Complexity: O(N) time and O(N) space.
    """
    n = len(x)
    if k <= 0:
        return np.array([], dtype=x.dtype)
    if k == 1:
        return np.array(x, dtype=x.dtype)
    if k > n:
        return np.array([], dtype=x.dtype)

    # Use float64 for the cumulative sum to maintain precision and prevent overflow
    # cumsum is O(N)
    cumsum = np.cumsum(x, dtype=np.float64)
    
    # Pre-allocate the result array
    # The length of the result is n - k + 1
    res = np.empty(n - k + 1, dtype=np.float64)
    
    # The sum of x[i:i+k] is cumsum[i+k-1] - cumsum[i-1]
    # For i=0: res[0] = cumsum[k-1]
    # For i>0: res[i] = cumsum[i+k-1] - cumsum[i-1]
    
    # Set the first element
    res[0] = cumsum[k - 1]
    
    # Compute the rest of the sums using in-place subtraction to save memory/time
    # res[1:] = cumsum[k:] - cumsum[:n-k]
    np.subtract(cumsum[k:], cumsum[:n - k], out=res[1:])
    
    # Perform in-place division to get the mean
    res /= k
    
    # Cast back to the original dtype if necessary
    if res.dtype == x.dtype:
        return res
    return res.astype(x.dtype)
