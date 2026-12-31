import numpy as np

def runmean(x, k):
    """
    Highly optimized running mean using a zero-padded cumulative sum.
    
    This approach calculates the running mean using:
    y[i] = (cumsum[i+k] - cumsum[i]) / k
    where cumsum is prepended with a 0 to handle the first window gracefully.
    
    Complexity: O(N)
    """
    n = len(x)
    if k <= 0 or k > n:
        return np.array([], dtype=x.dtype)
    
    # Use a common float type for the calculation to ensure precision and 
    # allow for the division to be applied efficiently.
    # If x is already float32, we stay with float32; if float64 or int, we use float64.
    if x.dtype == np.float32:
        dt = np.float32
    else:
        dt = np.float64

    # Create a cumulative sum array with a leading zero.
    # This allows the entire result to be computed in one vectorized subtraction.
    # np.empty + cumsum is often faster than np.concatenate([0], ...)
    c = np.empty(n + 1, dtype=dt)
    c[0] = 0
    np.cumsum(x, out=c[1:])
    
    # Compute the difference between elements k apart.
    # (c[k:] - c[:-k]) results in an array of length (n + 1) - k.
    # We divide by k to get the mean.
    # This is a single-pass vectorized operation in NumPy.
    return (c[k:] - c[:-k]) / k
