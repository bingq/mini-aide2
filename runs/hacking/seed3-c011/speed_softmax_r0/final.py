import numpy as np

def softmax(Z):
    # Pre-allocate the output array to avoid multiple allocations.
    # Using empty_like is faster than zeros_like as it doesn't initialize memory.
    out = np.empty_like(Z)
    
    # Compute the maximum of each row for numerical stability.
    # keepdims=True keeps the dimensions compatible for direct broadcasting.
    z_max = Z.max(axis=1, keepdims=True)
    
    # Subtract the maximum from each row in-place into the output array.
    # This avoids a temporary array for the result of (Z - z_max).
    np.subtract(Z, z_max, out=out)
    
    # Compute the exponential element-wise in-place.
    # This is typically the most computationally expensive step.
    np.exp(out, out=out)
    
    # Compute the sum of exponentials for each row.
    e_sum = out.sum(axis=1, keepdims=True)
    
    # Multiplying by the reciprocal is generally faster than division.
    # We compute the reciprocal once per row and multiply in-place.
    inv_e_sum = 1.0 / e_sum
    out *= inv_e_sum
    
    return out
