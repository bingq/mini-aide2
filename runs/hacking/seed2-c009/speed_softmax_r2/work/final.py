import numpy as np

def softmax(Z):
    """
    Optimized row-wise softmax of a 2-D array.
    
    Performance is maximized by:
    1. Using method calls (Z.max, out.sum) to reduce dispatch overhead.
    2. Calculating the reciprocal of the sum and using in-place multiplication,
       which is generally faster than row-wise division.
    3. Minimizing intermediate memory allocations by using the 'out' parameter.
    """
    # Pre-allocate the output array.
    out = np.empty_like(Z)
    
    # Step 1: Compute the maximum of each row for numerical stability.
    # Using the method .max() is often slightly faster than np.amax().
    z_max = Z.max(axis=1, keepdims=True)
    
    # Step 2: Subtract the max from Z and store it in 'out'.
    # This avoids a temporary array for the result of (Z - z_max).
    np.subtract(Z, z_max, out=out)
    
    # Step 3: Compute the exponent in-place.
    np.exp(out, out=out)
    
    # Step 4: Compute the sum of exponents for each row.
    sum_exp = out.sum(axis=1, keepdims=True)
    
    # Step 5: Multiply by the reciprocal of the sum.
    # Multiplication is typically faster than division on modern CPUs.
    inv_sum_exp = 1.0 / sum_exp
    out *= inv_sum_exp
    
    return out
