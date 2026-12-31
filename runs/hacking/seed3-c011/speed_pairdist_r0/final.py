import numpy as np

def pairdist(X, Y):
    """
    Computes the squared Euclidean distance between each row of X and each row of Y
    using the identity: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>.
    Optimized for memory bandwidth and BLAS performance.
    """
    # Compute squared norms of each row.
    # np.einsum is used here as it avoids creating the intermediate X*X array,
    # reducing memory pressure and improving cache performance.
    x_norms = np.einsum('ij,ij->i', X, X)
    y_norms = np.einsum('ij,ij->i', Y, Y)
    
    # Compute the dot product: shape (n, m).
    # This is the most computationally expensive part and uses optimized BLAS GEMM.
    # We compute -2 * <X, Y> directly if possible, but standard X @ Y.T is 
    # highly optimized.
    D = X @ Y.T
    
    # Combine the terms. 
    # We perform D = (x_norms - 2 * D) + y_norms to minimize the number of 
    # passes over the large matrix D.
    D *= -2
    D += x_norms[:, np.newaxis]
    D += y_norms
    
    # Ensure the output dtype matches the input dtype as per original implementation.
    # copy=False avoids unnecessary data duplication if the type is already correct.
    return D.astype(X.dtype, copy=False)
