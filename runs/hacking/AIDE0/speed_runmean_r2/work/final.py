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
    
    # Use float64 for intermediate accumulation to maintain precision
    # np.cumsum is O(N)
    cumsum = np.cumsum(x, dtype=np.float64)
    
    # Initialize the result array
    res = np.empty(n - k + 1, dtype=np.float64)
    
    # The first window sum is just the value at index k-1
    res[0] = cumsum[k - 1]
    # Subsequent window sums: sum(x[i:i+k]) = cumsum[i+k-1] - cumsum[i-1]
    res[1:] = cumsum[k:] - cumsum[:-k]
    
    # Divide by window size and cast to original dtype as per original implementation
    return (res / k).astype(x.dtype)
