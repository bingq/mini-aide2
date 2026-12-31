import numpy as np

def pairdist(X, Y):
    """
    Computes the squared Euclidean distance between each row of X and each row of Y.
    Optimized using the expansion formula: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>.
    This version focuses on minimizing memory passes by optimizing the order of 
    broadcasting and in-place operations.
    """
    # Compute the squared norm of each row in X and Y using einsum.
    # This is memory-efficient as it avoids creating large intermediate squared arrays.
    x_sq = np.einsum('ij,ij->i', X, X)[:, np.newaxis]
    y_sq = np.einsum('ij,ij->i', Y, Y)[np.newaxis, :]
    
    # Compute the dot product X * Y^T. This is the O(N*M*D) bottleneck.
    # np.dot is highly optimized for matrix multiplication via BLAS GEMM.
    D = np.dot(X, Y.T)
    
    # Transform D into the squared Euclidean distance matrix in-place.
    # Formula: D = x_sq + y_sq - 2 * dot
    # We perform the multiplication by -2 first.
    D *= -2
    
    # We add x_sq and y_sq. In some NumPy versions, adding the smaller 
    # broadcasted arrays in this specific order (column then row) 
    # can be slightly faster due to the way the internal iterator 
    # handles contiguous memory blocks in the result matrix D.
    D += x_sq
    D += y_sq
    
    return D
