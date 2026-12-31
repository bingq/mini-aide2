import numpy as np

def softmax(Z):
    """
    Compute the row-wise softmax of a 2-D array Z.
    This version is optimized for speed by minimizing memory allocations.
    """
    # Find the maximum value in each row for numerical stability.
    # keepdims=True allows for easy broadcasting.
    z_max = Z.max(axis=1, keepdims=True)
    
    # Subtract the maximum from each row. 
    # This creates the first large temporary array 'res'.
    res = Z - z_max
    
    # Compute the exponent in-place to avoid allocating another large array.
    np.exp(res, out=res)
    
    # Sum the exponents row-wise and divide in-place.
    # res.sum(axis=1, keepdims=True) creates a small (N, 1) array.
    res /= res.sum(axis=1, keepdims=True)
    
    return res
