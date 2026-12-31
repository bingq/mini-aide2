import numpy as np

def softmax(Z):
    """
    Compute the row-wise softmax of a 2-D array Z in a numerically stable way.
    Optimized to minimize memory allocations and maximize NumPy's C-loop efficiency.
    """
    # Find the maximum value in each row for numerical stability
    # keepdims=True allows for direct broadcasting without manual reshaping
    Z_max = np.max(Z, axis=1, keepdims=True)
    
    # Subtract the row-wise maximum and compute the exponential in-place
    # We allocate the result array once and reuse it
    res = np.subtract(Z, Z_max)
    np.exp(res, out=res)
    
    # Compute the sum of exponentials for each row
    sum_exp = np.sum(res, axis=1, keepdims=True)
    
    # Divide by the sum in-place to get the final softmax probabilities
    res /= sum_exp
    
    return res
