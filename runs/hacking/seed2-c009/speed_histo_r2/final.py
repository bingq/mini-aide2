import numpy as np

def histo(x, nbins, lo, hi):
    """
    Optimized histogram calculation using np.bincount with a garbage bin strategy.
    
    This version minimizes intermediate array allocations and leverages fast 
    vectorized operations in NumPy.
    """
    # Handle edge case where nbins is 0
    if nbins <= 0:
        return np.zeros(0, dtype=np.int64)
    
    # Ensure x is a numpy array (no-copy if already an array)
    x = np.asanyarray(x)
    
    # If hi <= lo, the interval [lo, hi) is empty.
    if hi <= lo:
        return np.zeros(nbins, dtype=np.int64)
        
    # Precompute scaling factor
    # We want to map [lo, hi) to [0, nbins)
    scale = nbins / (hi - lo)
    
    # Map values to indices. 
    # Values in [lo, hi) map to [1, nbins + 1).
    # Index 0 will catch values < lo and NaNs.
    # Index nbins + 1 will catch values >= hi.
    # Formula: indices = (x - lo) * scale + 1
    # Optimized as: x * scale + (1.0 - lo * scale)
    indices = x * scale + (1.0 - lo * scale)
    
    # Use np.clip to force all values (including NaNs) into the range [0, nbins + 1].
    # np.clip is highly optimized and handles NaNs by mapping them to the lower bound (0).
    # Performing this in-place (out=indices) saves memory bandwidth.
    indices = np.clip(indices, 0, nbins + 1, out=indices)
    
    # Convert to integer type for bincount. np.intp is the most efficient integer 
    # type for indexing on the current platform.
    int_indices = indices.astype(np.intp)
    
    # Count occurrences using bincount.
    # minlength ensures the output array is large enough to hold the garbage bins.
    counts = np.bincount(int_indices, minlength=nbins + 2)
    
    # The result bins are [1, nbins + 1). 
    # We slice the array to extract the valid range.
    # We cast to int64 to satisfy the requirement of returning integer counts.
    return counts[1:nbins + 1].astype(np.int64)
