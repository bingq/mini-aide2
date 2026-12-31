import numpy as np

def histo(x, nbins, lo, hi):
    # Ensure x is a numpy array for vectorized operations
    x = np.asarray(x)
    
    # Calculate the scaling factor to map values to bin indices.
    # Original logic: w = (hi - lo) / nbins; index = int((v - lo) // w)
    # This is equivalent to: index = floor((v - lo) * nbins / (hi - lo))
    scale = nbins / (hi - lo)
    
    # Calculate indices for all elements. 
    # The cast to int64 performs the truncation (floor) required by the original logic.
    # We calculate the indices first; values outside [lo, hi) will be handled later.
    indices = ((x - lo) * scale).astype(np.int64)
    
    # Identify values that fall outside the [lo, hi) range.
    # We combine the conditions into a single mask.
    # Using the bitwise OR operator '|' on boolean arrays is efficient in NumPy.
    mask = (x < lo) | (x >= hi)
    
    # Map all out-of-range values to a "garbage" bin at index 'nbins'.
    # This bin will be ignored in the final result.
    # Using in-place assignment minimizes memory overhead.
    indices[mask] = nbins
    
    # np.bincount is the most efficient way to aggregate counts for integer indices.
    # We count up to nbins + 1 to accommodate the garbage bin at the end.
    counts = np.bincount(indices, minlength=nbins + 1)
    
    # Return only the first 'nbins' counts (0 to nbins-1).
    # The result is cast to int64 to ensure it matches the expected output type.
    return counts[:nbins].astype(np.int64)
