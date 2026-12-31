import numpy as np

def softmax(Z):
    # Pre-allocate the output array to avoid multiple re-allocations
    # and ensure we have a contiguous block of memory.
    out = np.empty_like(Z)
    
    # Compute the maximum value for each row for numerical stability.
    # Using the .max() method is often slightly faster than np.max().
    row_max = Z.max(axis=1, keepdims=True)
    
    # Subtract row_max from Z directly into the pre-allocated 'out' array.
    # This avoids the creation of a temporary array for the subtraction result.
    np.subtract(Z, row_max, out=out)
    
    # Compute the exponent in-place to reuse the memory in 'out'.
    np.exp(out, out=out)
    
    # Compute the sum of exponents for each row.
    # keepdims=True allows for efficient broadcasting in the next step.
    row_sum = out.sum(axis=1, keepdims=True)
    
    # Divide each row by its sum in-place to get the final probabilities.
    # In-place division minimizes memory bandwidth usage.
    out /= row_sum
    
    return out
