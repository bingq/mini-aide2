import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    """
    Optimized bin packing using First Fit Decreasing (FFD) and iterative improvement.
    """
    start_time = time.time()
    n = len(sizes)
    if n == 0:
        return []

    # Initial solution: First Fit Decreasing
    # Store as list of (indices, current_load)
    indexed_sizes = sorted(enumerate(sizes), key=lambda x: x[1], reverse=True)
    
    def first_fit(items):
        bins = []
        loads = []
        for idx, size in items:
            placed = False
            for b in range(len(bins)):
                if loads[b] + size <= capacity + 1e-11:
                    bins[b].append(idx)
                    loads[b] += size
                    placed = True
                    break
            if not placed:
                bins.append([idx])
                loads.append(size)
        return bins, loads

    best_bins, best_loads = first_fit(indexed_sizes)
    
    # Iterative improvement: try to eliminate the smallest bins
    # or find better configurations through randomized FFD
    iteration = 0
    while time.time() - start_time < time_limit * 0.85:
        iteration += 1
        
        # Strategy 1: Shuffle items slightly and re-run FFD
        # We keep the general descending order but add noise
        current_items = list(indexed_sizes)
        # Randomly pick a few items and move them slightly to explore neighbors
        for _ in range(int(n * 0.05) + 1):
            idx1 = random.randint(0, n - 1)
            idx2 = max(0, min(n - 1, idx1 + random.randint(-5, 5)))
            current_items[idx1], current_items[idx2] = current_items[idx2], current_items[idx1]
            
        current_bins, current_loads = first_fit(current_items)
        
        if len(current_bins) < len(best_bins):
            best_bins, best_loads = current_bins, current_loads
        
        # Strategy 2: Attempt to empty the least-filled bin
        if len(best_bins) > 1:
            # Find index of bin with minimum load
            min_idx = 0
            min_load = best_loads[0]
            for i in range(1, len(best_loads)):
                if best_loads[i] < min_load:
                    min_load = best_loads[i]
                    min_idx = i
            
            # Try to redistribute items from the smallest bin
            temp_bins = [list(b) for i, b in enumerate(best_bins) if i != min_idx]
            temp_loads = [l for i, l in enumerate(best_loads) if i != min_idx]
            items_to_move = sorted([(idx, sizes[idx]) for idx in best_bins[min_idx]], 
                                   key=lambda x: x[1], reverse=True)
            
            success = True
            for idx, size in items_to_move:
                placed = False
                # Try Best Fit for these specific items
                best_fit_idx = -1
                max_remaining = -1.0
                for b in range(len(temp_bins)):
                    remaining = capacity - temp_loads[b]
                    if size <= remaining + 1e-11:
                        # We want the bin that will be most full after placement
                        if best_fit_idx == -1 or remaining < max_remaining:
                            max_remaining = remaining
                            best_fit_idx = b
                
                if best_fit_idx != -1:
                    temp_bins[best_fit_idx].append(idx)
                    temp_loads[best_fit_idx] += size
                else:
                    success = False
                    break
            
            if success:
                best_bins, best_loads = temp_bins, temp_loads

    return best_bins
