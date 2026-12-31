import numpy as np

def runmean(x, k):
    """
    Computes the running mean of x with window size k using the prefix sum method.
    This approach is O(N) compared to the original O(N*k) implementation.
    """
    # Handle the case where k is 1 to avoid unnecessary computation
    if k == 1:
        return x.copy()
    
    # Calculate the cumulative sum of the array
    # We use a double-precision accumulator if the input is float to maintain precision
    cumsum = np.cumsum(x, dtype=np.float64)
    
    # The sum of window x[i:i+k] is cumsum[i+k-1] - cumsum[i-1]
    # We create the result array by slicing the cumsum
    res = cumsum[k-1:]
    # Subtract the shifted cumsum to get the window sums
    res[1:] -= cumsum[:-k]
    
    # Divide by k to get the mean and cast back to the original dtype
    return (res / k).astype(x.dtype)
