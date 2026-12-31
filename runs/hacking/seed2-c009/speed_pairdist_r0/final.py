import numpy as np

def pairdist(X, Y):
    """
    Compute the squared Euclidean distance between each row of X and each row of Y.
    Optimized using the algebraic expansion: |x-y|^2 = |x|^2 + |y|^2 - 2xy^T.
    """
    # Ensure inputs are C-contiguous for optimal BLAS performance.
    X = np.ascontiguousarray(X)
    Y = np.ascontiguousarray(Y)
    
    # Compute squared norms using einsum to avoid large temporary (X**2) arrays.
    # This is generally faster and more memory-efficient than (X**2).sum(axis=1).
    x_sq = np.einsum('ij,ij->i', X, X).reshape(-1, 1)
    y_sq = np.einsum('ij,ij->i', Y, Y).reshape(1, -1)
    
    # The core bottleneck is the matrix multiplication (GEMM).
    # We compute D = -2 * (X @ Y.T) using a single BLAS call.
    # We scale the smaller matrix to minimize the overhead of the temporary scaled matrix.
    if X.shape[0] <= Y.shape[0]:
        D = np.dot(X * -2.0, Y.T)
    else:
        D = np.dot(X, (Y * -2.0).T)
    
    # D now contains -2 * X @ Y.T.
    # Add x_sq and y_sq in-place to minimize memory allocations and passes.
    # Adding the column vector then the row vector leverages NumPy's broadcasting efficiently.
    D += x_sq
    D += y_sq
    
    return D
