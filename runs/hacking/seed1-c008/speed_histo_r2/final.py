import numpy as np

def histo(x, nbins, lo, hi):
    # Flatten the input array to ensure it's 1D
    x = x.ravel()
    
    # Handle the case where the range is invalid or empty
    if hi <= lo:
        return np.zeros(nbins, dtype=np.int64)

    # Pre-calculate the scaling factor to avoid repeated divisions
    scale = nbins / (hi - lo)
    
    # Calculate indices for all elements. 
    # Values < lo will result in negative indices.
    # Values >= hi will result in indices >= nbins.
    indices = ((x - lo) * scale).astype(np.intp)
    
    # Use a single mask to identify values within [lo, hi).
    # This is faster than separate checks for lo and hi.
    # However, to avoid the overhead of indexing x[mask], we can
    # clip indices to a range [0, nbins]. 
    # Values originally outside [lo, hi) will fall into either:
    # 1. Negative values (from x < lo)
    # 2. Values >= nbins (from x >= hi)
    
    # We map all "out of bounds" values to the index `nbins`.
    # First, handle values >= hi or values that rounded up to nbins due to precision.
    mask = (x < lo) | (x >= hi)
    indices[mask] = nbins
    
    # Safety check for precision: ensure no negative indices or indices >= nbins
    # (Though the mask handles x < lo, floating point edge cases might exist)
    # np.clip is efficient for this.
    np.clip(indices, 0, nbins, out=indices)
    
    # bincount on nbins + 1 elements. The last element (index nbins) 
    # collects all values outside the [lo, hi) range.
    counts = np.bincount(indices, minlength=nbins + 1)
    
    # Return only the first nbins
    return counts[:nbins].astype(np.int64)
