import numpy as np

def softmax(Z):
    """
    Compute the row-wise softmax of a 2-D array Z in a numerically stable way.
    Optimized for speed by minimizing memory allocations and using in-place operations.
    """
    # Find the maximum value in each row for numerical stability
    # Using the method Z.max is often slightly faster than np.max(Z)
    row_max = Z.max(axis=1)
    
    # Pre-allocate the result array to avoid multiple large allocations
    # We perform the subtraction directly into this array
    res = np.subtract(Z, row_max[:, np.newaxis])
    
    # Compute the exponent in-place
    np.exp(res, out=res)
    
    # Compute the sum of exponents for each row
    row_sum = res.sum(axis=1)
    
    # Multiplication by the reciprocal is generally faster than division.
    # We compute the reciprocal once per row and multiply in-place.
    inv_row_sum = 1.0 / row_sum
    res *= inv_row_sum[:, np.newaxis]
    
    return res
