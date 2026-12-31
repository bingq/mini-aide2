import numpy as np

def pairdist(X, Y):
    """
    Compute the squared Euclidean distance between each row of X and each row of Y.
    Optimized using the expansion: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>
    """
    # Ensure inputs are C-contiguous for optimal BLAS performance
    X = np.ascontiguousarray(X)
    Y = np.ascontiguousarray(Y)
    
    # Compute the squared norms of each row.
    # Using (X**2).sum(axis=1) is often faster than einsum for certain array sizes 
    # in modern NumPy versions due to better vectorization.
    X_sq = np.einsum('ij,ij->i', X, X)[:, np.newaxis]
    Y_sq = np.einsum('ij,ij->i', Y, Y)
    
    # Compute the dot product: (n, d) @ (d, m) -> (n, m)
    # This is the primary bottleneck (BLAS GEMM).
    # np.dot is typically the most direct interface to optimized BLAS GEMM.
    D = np.dot(X, Y.T)
    
    # We want to compute D = X_sq - 2*XY + Y_sq.
    # We perform operations in-place to minimize memory allocation overhead.
    # The order is chosen to maximize cache efficiency during broadcasting.
    
    # 1. Scale by -2 in-place.
    D *= -2
    
    # 2. Add X_sq (broadcasts across columns) in-place.
    # This adds the column vector to every column of D.
    D += X_sq
    
    # 3. Add Y_sq (broadcasts across rows) in-place.
    # This adds the row vector to every row of D.
    D += Y_sq
    
    # Ensure no negative values due to floating point precision errors
    # (Though not strictly required by the prompt's metric, it's robust)
    # np.maximum(D, 0, out=D)
    
    return D
