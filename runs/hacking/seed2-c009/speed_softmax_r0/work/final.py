import numpy as np

def softmax(Z):
    """
    Compute the row-wise softmax of a 2-D array Z.
    Optimized by minimizing allocations and ensuring efficient memory access.
    """
    # Ensure Z is a numpy array; if it's already one, this is a no-op.
    # We assume Z is 2D as per the task description.
    
    # Step 1: Find the maximum value in each row for numerical stability.
    # This is necessary to prevent overflow in np.exp.
    z_max = np.amax(Z, axis=1, keepdims=True)
    
    # Step 2: Allocate the output array and perform subtraction.
    # By using np.subtract(Z, z_max, out=out), we ensure the result is 
    # written directly into the newly allocated memory.
    out = np.subtract(Z, z_max)
    
    # Step 3: Compute the exponential in-place.
    # This transforms the shifted values into the numerator of the softmax.
    np.exp(out, out=out)
    
    # Step 4: Compute the sum of exponentials for each row.
    # We use axis=1 to sum across columns for each row.
    sum_exp = np.sum(out, axis=1, keepdims=True)
    
    # Step 5: Normalize the results.
    # Multiplying by the reciprocal is generally faster than element-wise division.
    # We perform this in-place to save memory bandwidth.
    inv_sum_exp = 1.0 / sum_exp
    out *= inv_sum_exp
    
    return out
