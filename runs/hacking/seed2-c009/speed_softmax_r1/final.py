import numpy as np

def softmax(Z):
    """
    Highly optimized row-wise softmax using vectorized NumPy operations.
    
    This implementation minimizes memory allocations by using in-place operations
    and leverages NumPy's internal broadcasting for maximum speed. It also
    uses multiplication by the reciprocal for the normalization step, which
    is typically faster than division.
    
    Args:
        Z: A 2-D numpy array of shape (N, M).
        
    Returns:
        A 2-D numpy array of the same shape where each row sums to 1.
    """
    # Pre-allocate the output array to avoid multiple re-allocations.
    # empty_like is faster than zeros_like as it doesn't zero-initialize.
    out = np.empty_like(Z)
    
    # Step 1: Compute the maximum of each row for numerical stability.
    # Using the method Z.max is slightly faster than np.max(Z).
    z_max = Z.max(axis=1, keepdims=True)
    
    # Step 2: Subtract the row maximum from each element in-place.
    # This prevents overflow during the exponentiation step.
    np.subtract(Z, z_max, out=out)
    
    # Step 3: Compute the exponential of each element in-place.
    # This is the most computationally expensive part.
    np.exp(out, out)
    
    # Step 4: Compute the sum of exponentials for each row.
    z_sum = out.sum(axis=1, keepdims=True)
    
    # Step 5: Normalize each row using multiplication by the reciprocal.
    # Multiplication is generally faster than division on most hardware.
    inv_z_sum = 1.0 / z_sum
    np.multiply(out, inv_z_sum, out=out)
    
    return out
