import numpy as np

def softmax(Z):
    # Compute the maximum value along each row for numerical stability.
    # Subtract it from Z to create the primary 'out' array in one optimized step.
    # This leverages NumPy's internal memory management for the initial allocation.
    out = Z - Z.max(axis=1, keepdims=True)
    
    # Compute the exponential in-place within the 'out' array.
    # This is the most computationally intensive step and benefits from in-place execution.
    np.exp(out, out=out)
    
    # Compute the sum of exponentials along each row.
    # Storing this in a variable ensures the reduction is performed efficiently.
    row_sum = out.sum(axis=1, keepdims=True)
    
    # Normalize the exponentials by dividing by the row sums in-place.
    # The /= operator is a highly optimized in-place division in NumPy,
    # minimizing the creation of additional large intermediate arrays.
    out /= row_sum
    
    return out
