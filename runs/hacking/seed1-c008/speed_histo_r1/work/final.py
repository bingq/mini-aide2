import numpy as np

def histo(x, nbins, lo, hi):
    """
    Highly optimized histogram calculation using np.bincount.
    
    Args:
        x: Input array-like.
        nbins: Number of bins.
        lo: Lower bound of the range.
        hi: Upper bound of the range.
        
    Returns:
        An array of integer counts.
    """
    if nbins <= 0:
        return np.array([], dtype=np.int64)
    
    x = np.asarray(x)
    if x.size == 0:
        return np.zeros(nbins, dtype=np.int64)

    # Calculate scale factor
    # Use a double-precision scale to maintain accuracy
    scale = nbins / (hi - lo)
    
    # Calculate indices for all elements.
    # We want to map [lo, hi) to [1, nbins].
    # Values < lo will be <= 0.
    # Values >= hi will be >= nbins + 1.
    # We use np.floor to handle the mapping and then cast to intp.
    # Adding 1 shifts the valid range to [1, nbins].
    indices = np.floor((x - lo) * scale).astype(np.intp) + 1
    
    # Clip indices to stay within [0, nbins + 1].
    # 0 is the "underflow" bin, nbins + 1 is the "overflow" bin.
    # This is faster than boolean masking.
    np.clip(indices, 0, nbins + 1, out=indices)
    
    # Use bincount to count occurrences in all bins including under/overflow.
    # minlength ensures the output array is large enough.
    counts = np.bincount(indices, minlength=nbins + 2)
    
    # The result is the slice excluding the underflow (0) and overflow (nbins + 1) bins.
    return counts[1:nbins + 1].astype(np.int64)
