import numpy as np

def histo(x, nbins, lo, hi):
    # Ensure x is a numpy array and flatten it to speed up processing
    x = np.asarray(x).ravel()
    
    if nbins <= 0:
        return np.zeros(0, dtype=np.int64)
    
    # Calculate the inverse width to use multiplication instead of division
    inv_w = nbins / (hi - lo)
    
    # Calculate indices. We use (x - lo) * inv_w to match the original logic:
    # int((v - lo) // ((hi - lo) / nbins))
    # Note: Using a single expression to reduce intermediate allocations
    indices = (x - lo) * inv_w
    
    # Filter values that fall within [lo, hi)
    # This is equivalent to 0 <= indices < nbins
    mask = (indices >= 0) & (indices < nbins)
    
    # Extract valid indices and convert to integer in one step
    # np.bincount is highly optimized for integer arrays
    counts = np.bincount(indices[mask].astype(np.intp), minlength=nbins)
    
    # Return as int64 as required by the metric/original behavior
    return counts.astype(np.int64)
