import numpy as np

def pairdist(X, Y):
    """
    Compute the squared Euclidean distance between each row of X and each row of Y.
    Uses the identity: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>
    
    This implementation focuses on maximizing BLAS efficiency and minimizing 
    memory allocations by performing operations in-place.
    """
    # Ensure inputs are numpy arrays
    X = np.asarray(X)
    Y = np.asarray(Y)
    
    # Calculate squared norms: sum(X^2, axis=1)
    # einsum is generally faster than (X**2).sum(axis=1) because it avoids 
    # the creation of the intermediate X**2 array.
    x_sq = np.einsum('ij,ij->i', X, X)[:, np.newaxis]
    y_sq = np.einsum('ij,ij->i', Y, Y)
    
    # Compute the cross term: D = X @ Y.T
    # np.dot is the standard interface for the BLAS GEMM operation.
    D = np.dot(X, Y.T)
    
    # Transform D into the squared Euclidean distance: D = x_sq - 2*D + y_sq
    # We perform these operations in-place to save memory bandwidth.
    # The order (scaling then adding) is chosen to minimize passes over the large D matrix.
    D *= -2.0
    D += x_sq
    D += y_sq
    
    return D
