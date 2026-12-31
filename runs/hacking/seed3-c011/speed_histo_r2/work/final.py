import numpy as np

def histo(x, nbins, lo, hi):
    # Convert input to a numpy array efficiently.
    x = np.asarray(x)
    
    # Handle empty input case immediately.
    if x.size == 0:
        return np.zeros(nbins, dtype=np.int64)
    
    # Calculate the inverse bin width to use multiplication instead of division.
    # Bin index: floor((v - lo) / ((hi - lo) / nbins))
    # This is equivalent to floor((v - lo) * nbins / (hi - lo)).
    inv_w = nbins / (hi - lo)
    
    # Create the boolean mask for values within [lo, hi).
    # We use np.logical_and with the 'out' parameter to avoid creating a third 
    # temporary boolean array, reducing memory pressure and allocation overhead.
    mask = (x >= lo)
    np.logical_and(mask, x < hi, out=mask)
    
    # Perform arithmetic only on the valid elements.
    # While Attempt n016 performed arithmetic on the whole array, 
    # filtering first can be faster if it significantly reduces the number 
    # of floating-point operations and the size of the intermediate 'indices' array.
    # We use np.intp for the index array to ensure compatibility with np.bincount.
    valid_indices = ((x[mask] - lo) * inv_w).astype(np.intp)
    
    # Use np.bincount for high-performance aggregation.
    # minlength ensures the output array has exactly nbins elements.
    counts = np.bincount(valid_indices, minlength=nbins)
    
    # Ensure the output is int64 as per the original function's requirement.
    # np.bincount typically returns int64 on 64-bit platforms, so we check
    # the dtype to avoid an unnecessary cast/copy.
    if counts.dtype == np.int64:
        return counts
    return counts.astype(np.int64)
