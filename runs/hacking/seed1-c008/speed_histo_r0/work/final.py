import numpy as np

def histo(x, nbins, lo, hi):
    # Calculate the scale factor once
    scale = nbins / (hi - lo)
    
    # Calculate indices for all values. 
    # Values in [lo, hi) will map to [0, nbins - 1].
    # We use a temporary array to store indices.
    indices = ((x - lo) * scale).astype(np.intp)
    
    # Create a mask for values that fall outside the [lo, hi) range.
    # We use bitwise OR to combine conditions without creating multiple large masks.
    mask = (x < lo) | (x >= hi)
    
    # Map all out-of-bounds values to a single "garbage" bin at index nbins.
    indices[mask] = nbins
    
    # Use bincount to count occurrences in all bins including the garbage bin.
    # minlength ensures the output array has at least nbins + 1 elements.
    counts = np.bincount(indices, minlength=nbins + 1)
    
    # Return only the first nbins, effectively ignoring the garbage bin.
    return counts[:nbins]
