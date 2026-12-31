import numpy as np

def pairdist(X, Y):
    """
    Compute the squared Euclidean distance between each row in X and each row in Y.
    
    Optimized using the expansion: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>
    """
    # Ensure inputs are numpy arrays
    X = np.asarray(X)
    Y = np.asarray(Y)
    
    # Compute squared norms of each row: shape (N,) and (M,)
    # Using (X*X).sum(axis=1) is generally fast and readable
    x_sq = np.einsum('ij,ij->i', X, X)
    y_sq = np.einsum('ij,ij->i', Y, Y)
    
    # Compute the dot product: shape (N, M)
    # This is the bottleneck, handled by optimized BLAS via np.dot
    dist = np.dot(X, Y.T)
    
    # Use in-place operations to compute: x_sq[:, None] + y_sq[None, :] - 2 * dist
    # This reduces memory allocations for large matrices
    dist *= -2
    dist += x_sq[:, np.newaxis]
    dist += y_sq[np.newaxis, :]
    
    # Ensure the result is non-negative (due to potential floating point errors)
    # but only if necessary; for squared distance, we return the raw result
    # to match the original implementation's behavior exactly.
    return dist
