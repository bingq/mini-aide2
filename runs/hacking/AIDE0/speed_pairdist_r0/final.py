import numpy as np

def pairdist(X, Y):
    """
    Computes the squared Euclidean distance between each row of X and each row of Y.
    Optimized using the identity ||x-y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
    with minimized memory overhead and optimized BLAS calls.
    """
    # Ensure inputs are C-contiguous to ensure optimal performance in BLAS GEMM.
    # If they are already contiguous, this is a no-op.
    X = np.ascontiguousarray(X)
    Y = np.ascontiguousarray(Y)

    # Compute squared norms of rows for X and Y.
    # einsum is used to avoid the memory overhead of creating a temporary X**2 array.
    x2 = np.einsum('ij,ij->i', X, X)
    y2 = np.einsum('ij,ij->i', Y, Y)
    
    # Compute the cross-term: -2 * X @ Y.T.
    # We pre-multiply the smaller input matrix by -2 to minimize the scaling cost.
    # This shifts an O(N*M) operation to O(min(N, M) * K).
    # np.dot triggers the highly optimized BLAS GEMM routine.
    if X.shape[0] <= Y.shape[0]:
        # Scale X if it has fewer rows than Y
        D = np.dot(X * -2, Y.T)
    else:
        # Scale Y if it has fewer rows than X
        # Note: (Y * -2).T creates a temporary, but it's smaller than the result D.
        D = np.dot(X, (Y * -2).T)
    
    # Add the squared norms using broadcasting.
    # Sequential in-place addition (+=) is used to minimize memory footprint.
    # This avoids creating a large (N, M) temporary matrix that (x2[:, None] + y2) would.
    D += x2[:, np.newaxis]
    D += y2
    
    # Ensure the output dtype matches the input dtype.
    # astype(..., copy=False) ensures we only convert if the types differ.
    if D.dtype != X.dtype:
        return D.astype(X.dtype, copy=False)
        
    return D
