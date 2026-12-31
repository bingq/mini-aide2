import numpy as np

def runmean(x, k):
    # Use a higher precision float for the cumulative sum to avoid overflow 
    # and maintain precision during subtraction.
    # np.cumsum with dtype=np.float64 handles both int and float inputs safely.
    cumsum = np.cumsum(x, dtype=np.float64)
    
    # Initialize the result array
    res = np.empty(len(x) - k + 1, dtype=np.float64)
    
    # The sum of x[i:i+k] is cumsum[i+k-1] - cumsum[i-1]
    res[0] = cumsum[k - 1]
    res[1:] = cumsum[k:] - cumsum[:-k]
    
    # Calculate the mean
    res /= k
    
    # Cast back to the original dtype to match the original function's behavior
    if x.dtype.kind in 'iu':
        # For integer types, np.array([float], dtype=int) truncates toward zero.
        # We use astype(x.dtype) to replicate this.
        return res.astype(x.dtype)
    else:
        return res.astype(x.dtype)
