import numpy as np

def pairdist(X, Y):
    """
    Computes the squared Euclidean distance between each row in X and each row in Y.
    Optimized using the identity: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>
    with in-place operations to minimize memory overhead.
    """
    # Compute the dot product: X @ Y.T
    # This is the most computationally intensive part, utilizing optimized BLAS.
    D = np.dot(X, Y.T)
    
    # Scale by -2 in-place to reuse the memory of the dot product result.
    D *= -2
    
    # Calculate squared norms of rows in X and Y.
    # einsum is often faster than (X**2).sum(axis=1) for calculating row-wise norms.
    x_sq = np.einsum('ij,ij->i', X, X)
    y_sq = np.einsum('ij,ij->i', Y, Y)
    
    # Add the squared norms using broadcasting.
    # D[i, j] = -2 * dot(X[i], Y[j]) + x_sq[i] + y_sq[j]
    # Adding x_sq (column-wise) and y_sq (row-wise) to the existing matrix D.
    D += x_sq[:, np.newaxis]
    D += y_sq[np.newaxis, :]
    
    return D
