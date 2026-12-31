import numpy as np

def softmax(Z):
    """
    Highly optimized row-wise softmax using vectorized NumPy operations.
    Focuses on minimizing memory overhead and maximizing cache efficiency
    by using in-place operations and optimized reduction calls.
    """
    # Ensure Z is a numpy array. np.asarray is generally faster than asanyarray.
    Z = np.asarray(Z)
    
    # Step 1: Find the maximum of each row for numerical stability.
    # Using the .max() method directly is often faster than np.amax().
    # Slicing with [:, None] can be faster than keepdims=True in some NumPy versions.
    row_max = Z.max(axis=1)[:, None]
    
    # Step 2: Pre-allocate the output array.
    # Using empty_like avoids the overhead of zero-initializing the memory.
    out = np.empty_like(Z)
    
    # Step 3: Subtract row_max from Z and store in 'out'.
    # This avoids creating a temporary array for the intermediate subtraction.
    np.subtract(Z, row_max, out=out)
    
    # Step 4: Compute the exponential in-place.
    # This is the most computationally expensive part of the function.
    np.exp(out, out=out)
    
    # Step 5: Sum the exponentials row-wise.
    # Using the .sum() method directly is often faster than np.add.reduce().
    row_sum = out.sum(axis=1)[:, None]
    
    # Step 6: Normalize the rows in-place.
    # Using np.divide with the out parameter ensures no temporary arrays are created.
    np.divide(out, row_sum, out=out)
    
    return out
