import numpy as np

def histo(x, nbins, lo, hi):
    # Ensure x is a numpy array for vectorized operations
    x = np.asanyarray(x)
    
    # Handle empty input case
    if x.size == 0:
        return np.zeros(nbins, dtype=np.int64)
    
    # Calculate the inverse width to replace division with multiplication
    # We use float64 for precision during index calculation
    inv_w = nbins / (hi - lo)
    
    # Compute indices: idx = (x - lo) * inv_w
    # We perform this in a way that minimizes intermediate allocations.
    # First, subtract lo (creates a new float array)
    idx = (x - lo)
    # Multiply by inv_w in-place
    idx *= inv_w
    
    # Convert to integer indices. Using np.intp is efficient for indexing.
    # Values outside [lo, hi) will result in indices < 0 or >= nbins.
    idx_int = idx.astype(np.intp)
    
    # We need to filter values where x < lo or x >= hi.
    # Instead of creating two boolean masks on the original x, we can 
    # identify valid indices directly. A value is valid if 0 <= idx_int < nbins.
    # However, floating point precision near the boundaries (lo, hi) means
    # we must check the original values to strictly adhere to [lo, hi).
    mask = (x >= lo)
    mask &= (x < hi)
    
    # Map all out-of-bounds values to a single 'garbage' bin at index 'nbins'.
    # We use the mask to overwrite invalid indices.
    # This is faster than filtering the array because it maintains the array size
    # and avoids a second allocation for a 'clean' array.
    idx_int[~mask] = nbins
    
    # np.bincount is the core optimized routine. 
    # It is highly efficient for counting occurrences of non-negative integers.
    # minlength ensures the output array is at least nbins + 1.
    counts = np.bincount(idx_int, minlength=nbins + 1)
    
    # The result is the first nbins. The garbage bin at index nbins is discarded.
    # Ensure the result is int64 as per the original implementation.
    # We slice first to minimize the work of the cast.
    res = counts[:nbins]
    if res.dtype == np.int64:
        return res
    else:
        return res.astype(np.int64)
