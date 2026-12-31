import numpy as np

def pairdist(X, Y):
    """
    Computes the squared Euclidean distance between rows of X and Y.
    Optimized using the identity: ||x - y||^2 = ||x||^2 + ||y||^2 - 2 * <x, y>
    with minimized memory allocations and optimized BLAS calls.
    """
    # Compute the dot product X @ Y.T. 
    # This is the O(N*M*K) bottleneck, handled by optimized BLAS (GEMM).
    # We use the @ operator (matmul) which is highly optimized for 2D matrices.
    xy = X @ Y.T
    
    # Compute squared norms: sum(X^2, axis=1).
    # einsum is often faster than (X**2).sum(axis=1) as it avoids large temporaries.
    x_sq = np.einsum('ij,ij->i', X, X)
    y_sq = np.einsum('ij,ij->i', Y, Y)
    
    # Combine terms: D = x_sq[:, None] + y_sq[None, :] - 2 * xy.
    # We perform the multiplication by -2 in-place to save memory.
    xy *= -2
    # We add the row and column vectors via broadcasting.
    # Performing these additions in-place reduces memory allocation overhead.
    xy += x_sq[:, np.newaxis]
    xy += y_sq[np.newaxis, :]
    
    # Due to floating point noise, values might be slightly negative.
    # The original implementation produces non-negative results.
    # np.maximum is efficient for ensuring non-negativity in-place.
    np.maximum(xy, 0, out=xy)
    
    # Return result cast to original dtype if necessary.
    # copy=False avoids an extra copy if the dtype already matches.
    return xy.astype(X.dtype, copy=False)
