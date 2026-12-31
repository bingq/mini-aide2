import numpy as np

def histo(x, nbins, lo, hi):
    # Ensure x is a numpy array to leverage vectorized operations.
    x = np.asarray(x)
    
    if x.size == 0:
        return np.zeros(nbins, dtype=np.int64)

    # Calculate the scale factor.
    # The original logic: index = int((v - lo) // ((hi - lo) / nbins))
    # This is equivalent to floor((v - lo) * nbins / (hi - lo)).
    scale = nbins / (hi - lo)
    
    # Calculate indices for the entire array at once.
    # We use np.floor to ensure that values < lo result in negative indices,
    # correctly matching the original Python // behavior for negative numbers.
    # This avoids the truncation-towards-zero issue of .astype(np.int32).
    indices = np.floor((x - lo) * scale).astype(np.int32)
    
    # Create a mask for values that fall within the valid range [0, nbins).
    # This handles both the [lo, hi) constraint and floating point edge cases.
    mask = (indices >= 0) & (indices < nbins)
    
    # Filter the indices using the mask. This is generally faster than 
    # filtering the raw data 'x' because 'indices' is already integer-typed.
    valid_indices = indices[mask]
    
    # Use np.bincount to aggregate the counts.
    # minlength ensures the output array has at least nbins elements.
    counts = np.bincount(valid_indices, minlength=nbins)
    
    # np.bincount might return a longer array if valid_indices contained 
    # values >= nbins, but our mask prevents that. 
    # We ensure the result is exactly nbins and int64.
    if counts.size != nbins:
        return counts[:nbins].astype(np.int64)
        
    return counts.astype(np.int64)
