import time
import random
import bisect

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    """
    Implements a Multi-start Randomized Best Fit Decreasing (RBFD) algorithm
    optimized with binary search for speed.
    """
    start_time = time.time()
    n = len(sizes)
    if n == 0:
        return []

    # Pre-calculate the theoretical lower bound to allow early exit
    total_sum = sum(sizes)
    lower_bound = int(total_sum / capacity + 0.9999999999)

    # Store items with original indices
    indexed_items = sorted([(sizes[i], i) for i in range(n)], key=lambda x: x[0], reverse=True)

    def fast_best_fit(items_to_pack):
        """
        Performs Best Fit packing in O(n log n) using bisect.
        """
        # bins_rem_caps stores (remaining_capacity, bin_id)
        # We keep it sorted by remaining_capacity to use bisect_left for Best Fit
        bins_rem_caps = []
        # bins_indices stores the list of item indices for each bin
        bins_indices = []
        
        for s, idx in items_to_pack:
            # Find the bin with the smallest remaining capacity that can still fit s
            # bisect_left finds the first element >= s
            it = bisect.bisect_left(bins_rem_caps, (s, -1))
            
            if it < len(bins_rem_caps):
                rem, b_idx = bins_rem_caps.pop(it)
                new_rem = rem - s
                bins_indices[b_idx].append(idx)
                bisect.insort(bins_rem_caps, (new_rem, b_idx))
            else:
                # No existing bin fits, create a new one
                new_b_idx = len(bins_indices)
                bins_indices.append([idx])
                bisect.insort(bins_rem_caps, (capacity - s, new_b_idx))
        
        return bins_indices

    # Initial solution: Standard Best Fit Decreasing (BFD)
    best_bins = fast_best_fit(indexed_items)
    best_count = len(best_bins)
    
    if best_count <= lower_bound:
        return best_bins

    # Iterative refinement within time limits
    # We use a slightly conservative time limit to ensure we return a result
    iteration = 0
    while time.time() - start_time < time_limit * 0.9:
        iteration += 1
        
        # Create a perturbation of the sorted items
        # Strategy: Randomly pick a small number of items and move them
        current_items = list(indexed_items)
        
        if iteration % 2 == 0:
            # Strategy A: Random Swaps
            num_swaps = random.randint(1, min(5, n))
            for _ in range(num_swaps):
                i, j = random.sample(range(n), 2)
                current_items[i], current_items[j] = current_items[j], current_items[i]
        else:
            # Strategy B: Jittering (re-sort with tiny noise)
            # This helps break ties differently and changes the Best Fit sequence
            current_items.sort(key=lambda x: x[0] + random.uniform(-0.001, 0.001), reverse=True)

        new_bins = fast_best_fit(current_items)
        
        if len(new_bins) < best_count:
            best_bins = new_bins
            best_count = len(new_bins)
            if best_count <= lower_bound:
                break
        
        # Safety break for very large N to avoid overhead
        if n > 5000 and iteration > 50:
            break

    return best_bins
