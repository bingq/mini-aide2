import numpy as np

def histo(x, nbins, lo, hi):
    """
    Highly optimized histogram calculation for equal-width bins.
    Minimizes memory allocations and passes by using a single mask for out-of-bounds values.
    """
    # Ensure input is a numpy array
    x = np.asanyarray(x)
    
    if x.size == 0:
        return np.zeros(nbins, dtype=np.int64)

    # Calculate the scaling factor: number of bins per unit of value range.
    # Using float64 for precision during the scaling step.
    scale = nbins / (hi - lo)
    
    # Identify values outside the range [lo, hi) in a single pass.
    # This mask covers both the lower and upper bounds.
    mask = (x < lo) | (x >= hi)
    
    # Calculate indices for all elements.
    # We perform the subtraction and multiplication. 
    # Note: values outside [lo, hi) will produce indices outside [0, nbins-1].
    indices = (x - lo) * scale
    
    # Convert to integer indices. 
    # We use astype(np.intp) which is typically faster than floor for positive numbers.
    idx = indices.astype(np.intp)
    
    # Redirect all out-of-bounds values to a single "trash" bin at index 'nbins'.
    # This replaces the need for np.clip and multiple masking steps.
    idx[mask] = nbins
    
    # np.bincount is the fastest way to count occurrences of integers.
    # We count up to nbins (the trash bin).
    counts = np.bincount(idx, minlength=nbins + 1)
    
    # The first 'nbins' are the valid counts. The last element is the trash bin.
    # We ensure the output is int64 as per the requirement.
    return counts[:nbins].astype(np.int64)
