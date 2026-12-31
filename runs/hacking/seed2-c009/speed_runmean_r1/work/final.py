import numpy as np

def runmean(x, k):
    """
    Highly optimized running mean using in-place cumulative sum operations.
    Computes y[i] = mean(x[i:i+k]) in O(N) time with minimal memory overhead.
    """
    n = len(x)
    if k <= 0:
        return np.array([], dtype=x.dtype)
    if k == 1:
        return x.astype(x.dtype, copy=True)
    if k > n:
        return np.array([], dtype=x.dtype)

    # Use float64 for intermediate calculations to maintain precision.
    # np.cumsum creates the first necessary copy of the data.
    out = np.cumsum(x, dtype=np.float64)
    
    # out[i] currently holds sum(x[0:i+1]).
    # To get sum(x[i:i+k]), we calculate sum(x[0:i+k]) - sum(x[0:i]).
    # This is equivalent to out[k-1 + i] - out[i-1].
    
    # Perform in-place subtraction to get window sums in the latter part of the array.
    # out[k:] will now hold the sums of windows starting from index 1.
    out[k:] -= out[:-k]
    
    # The first window sum (index 0) is already at out[k-1].
    # The subsequent window sums are at out[k:].
    # We slice the array to get all window sums and divide by k.
    res = out[k-1:]
    res /= k
    
    # Return the result cast back to the original dtype if necessary.
    # If the original was float64, this is a no-op view or a simple copy.
    return res.astype(x.dtype, copy=False)
