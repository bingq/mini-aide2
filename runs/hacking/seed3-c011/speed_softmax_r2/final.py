import numpy as np

def softmax(Z):
    """
    Highly optimized row-wise softmax using in-place NumPy operations
    and efficient method calls to minimize memory overhead.
    """
    # Pre-allocate the output array to avoid multiple large allocations.
    out = np.empty_like(Z)
    
    # Compute the maximum of each row for numerical stability.
    # Using the ndarray method .max() is slightly faster than np.max().
    row_max = Z.max(axis=1, keepdims=True)
    
    # Compute (Z - row_max) directly into the output array.
    # This avoids the creation of a temporary array for the subtraction.
    np.subtract(Z, row_max, out=out)
    
    # Compute the exponent in-place in the output array.
    np.exp(out, out=out)
    
    # Compute the sum of exponents for each row.
    # Using the ndarray method .sum() is slightly faster than np.sum().
    row_sum = out.sum(axis=1, keepdims=True)
    
    # Normalize the exponents in-place to get the final probabilities.
    # This reuses the memory of the 'out' array.
    out /= row_sum
    
    return out
