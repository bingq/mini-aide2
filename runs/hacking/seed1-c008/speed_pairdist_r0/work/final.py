import numpy as np

def pairdist(X, Y):
    """
    Compute the squared Euclidean distance between each row of X and each row of Y.
    Optimized using the identity: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>
    with in-place operations to minimize memory overhead.
    """
    # Compute the dot product X * Y.T
    # This is the most computationally intensive part (O(N*M*D))
    # and is handled by highly optimized BLAS routines.
    D = np.dot(X, Y.T)
    
    # Compute squared norms of each row. 
    # (X*X).sum(axis=1) is typically very fast in modern NumPy.
    x_norms = (X**2).sum(axis=1)
    y_norms = (Y**2).sum(axis=1)
    
    # Combine terms: D = x_norms - 2*dot + y_norms
    # We use in-place operations to avoid creating large temporary arrays.
    # D currently holds <X, Y.T>. 
    # Transform it to -2 * <X, Y.T>
    D *= -2
    
    # Add x_norms (broadcasted across columns)
    # D[i, j] = -2 * <X_i, Y_j> + ||X_i||^2
    D += x_norms[:, np.newaxis]
    
    # Add y_norms (broadcasted across rows)
    # D[i, j] = -2 * <X_i, Y_j> + ||X_i||^2 + ||Y_j||^2
    D += y_norms[np.newaxis, :]
    
    # Ensure the output matches the original dtype if necessary
    # (though np.dot and broadcasting usually preserve it).
    return D
