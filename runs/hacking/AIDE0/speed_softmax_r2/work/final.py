import numpy as np

def softmax(Z):
    # Compute the maximum of each row for numerical stability.
    # keepdims=True allows for efficient broadcasting.
    row_max = Z.max(axis=1, keepdims=True)
    
    # Subtract the row maximum from Z. 
    # This creates the first intermediate array which we will reuse.
    out = Z - row_max
    
    # Compute the exponential in-place to avoid allocating a new large array.
    np.exp(out, out=out)
    
    # Compute the sum of the exponentials for each row.
    row_sum = out.sum(axis=1, keepdims=True)
    
    # Multiply by the reciprocal instead of dividing, as multiplication is 
    # typically faster. We perform this in-place to save memory bandwidth.
    inv_row_sum = 1.0 / row_sum
    out *= inv_row_sum
    
    return out
