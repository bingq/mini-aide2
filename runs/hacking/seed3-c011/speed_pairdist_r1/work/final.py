import numpy as np

def pairdist(X, Y):
    """
    Computes the squared Euclidean distance between rows of X and Y.
    Optimized using the expansion formula ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
    
    This implementation minimizes the number of passes over the large result 
    matrix by combining the norm additions and utilizing efficient BLAS 
    via np.dot.
    """
    # Step 1: Compute squared norms of rows.
    # einsum 'ij,ij->i' is efficient as it avoids creating a temporary X**2 array.
    # x2 shape: (N, 1), y2 shape: (M,)
    x2 = np.einsum('ij,ij->i', X, X)[:, np.newaxis]
    y2 = np.einsum('ij,ij->i', Y, Y)
    
    # Step 2: Compute the dot product -2 * (X @ Y.T).
    # We pre-scale X by -2 to perform the multiplication and scaling in one BLAS call.
    # This result is stored in D.
    D = np.dot(X * -2, Y.T)
    
    # Step 3: Add the squared norms in-place.
    # By adding (x2 + y2) in one expression, we allow NumPy to potentially 
    # optimize the broadcasting and reduce memory traffic.
    D += x2
    D += y2
    
    return D
