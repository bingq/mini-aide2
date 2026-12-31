import numpy as np

def histo(x, nbins, lo, hi):
    # Ensure x is a numpy array for vectorized operations
    x = np.asarray(x)
    
    if x.size == 0:
        return np.zeros(nbins, dtype=np.int64)

    # Calculate the scaling factor to map [lo, hi) to [0, nbins)
    # w = (hi - lo) / nbins, so w_inv = nbins / (hi - lo)
    w_inv = nbins / (hi - lo)
    
    # Calculate indices using the same logic as the original: int((v - lo) // w)
    # We use np.floor to replicate the // behavior on the array.
    # Casting to np.int32 is efficient for memory and compatible with bincount.
    indices = np.floor((x - lo) * w_inv).astype(np.int32)
    
    # Optimization: Use unsigned integer view to perform a single-sided range check.
    # When viewed as uint32, any negative values (where x < lo) become very large,
    # exceeding nbins. This allows (0 <= indices < nbins) to be checked in one step,
    # reducing the number of temporary boolean arrays and passes over the data.
    mask = indices.view(np.uint32) < nbins
    
    # Use bincount to count occurrences of each valid index.
    # Applying the mask here is efficient as it avoids processing out-of-range values.
    counts = np.bincount(indices[mask], minlength=nbins)
    
    return counts.astype(np.int64)
