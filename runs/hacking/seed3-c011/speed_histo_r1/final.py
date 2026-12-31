import numpy as np

def histo(x, nbins, lo, hi):
    # Ensure x is a numpy array for vectorized operations
    x = np.asarray(x)
    
    # Pre-calculate the inverse width to replace division with multiplication
    # This avoids repeated division operations.
    inv_w = nbins / (hi - lo)
    
    # Calculate indices. This creates a float array and then an int64 array.
    # Truncation (astype) maps [lo, lo + width) to 0, [lo + width, lo + 2*width) to 1, etc.
    # Note: values slightly below lo (e.g., lo - 1e-15) might truncate to 0.
    indices = ((x - lo) * inv_w).astype(np.int64)
    
    # Identify values outside the [lo, hi) range.
    # We use a single combined mask to minimize memory passes.
    # np.logical_or with the 'out' parameter can be used, but the '|' operator 
    # on boolean arrays is already quite efficient in NumPy.
    mask = (x < lo)
    mask |= (x >= hi)
    
    # Redirect all out-of-bounds indices to a single dummy bin at index 'nbins'.
    # np.putmask is an efficient in-place operation that modifies 'indices' 
    # without creating a new array.
    np.putmask(indices, mask, nbins)
    
    # Count occurrences using bincount, which is highly optimized in C.
    # minlength=nbins+1 ensures the dummy bin is included in the result even if empty.
    counts = np.bincount(indices, minlength=nbins + 1)
    
    # Return the first 'nbins' counts, excluding the dummy bin.
    # The result of bincount is already int64 on 64-bit systems, but we 
    # ensure the type matches the requirement.
    return counts[:nbins].astype(np.int64)
