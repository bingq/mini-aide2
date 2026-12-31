import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    """
    Solves 1D bin packing using Best Fit Decreasing (BFD) followed by 
    a Targeted Bin Elimination local search to minimize the number of bins.
    """
    start_time = time.time()
    n = len(sizes)
    if n == 0:
        return []

    # 1. Initial Solution: Best Fit Decreasing (BFD)
    items = sorted([(sizes[i], i) for i in range(n)], key=lambda x: x[0], reverse=True)
    
    def get_bfd_solution(sorted_items):
        bins = []
        bin_loads = []
        for size, idx in sorted_items:
            best_bin_idx = -1
            min_remaining = capacity + 1.0
            for i in range(len(bins)):
                rem = capacity - bin_loads[i]
                if size <= rem + 1e-11:
                    if rem < min_remaining:
                        min_remaining = rem
                        best_bin_idx = i
            if best_bin_idx != -1:
                bins[best_bin_idx].append(idx)
                bin_loads[best_bin_idx] += size
            else:
                bins.append([idx])
                bin_loads.append(size)
        return bins, bin_loads

    best_bins, best_loads = get_bfd_solution(items)
    
    # Theoretical lower bound
    theoretical_min = int((sum(sizes) + capacity - 1e-9) // capacity)
    if len(best_bins) <= theoretical_min:
        return best_bins

    # 2. Local Search: Targeted Bin Elimination
    # Attempt to empty the bin with the smallest load (most empty space)
    while time.time() - start_time < time_limit * 0.85:
        # Sort bins by load ascending to target the emptiest bin
        indexed_bins = sorted(range(len(best_bins)), key=lambda i: best_loads[i])
        target_bin_idx = indexed_bins[0]
        target_items = best_bins[target_bin_idx][:]
        
        # Temporary copy of the solution to attempt elimination
        current_bins = [b[:] for i, b in enumerate(best_bins) if i != target_bin_idx]
        current_loads = [l for i, l in enumerate(best_loads) if i != target_bin_idx]
        
        success = True
        # Try to fit each item from the target bin into other bins
        for item_idx in target_items:
            item_size = sizes[item_idx]
            placed = False
            
            # Try Best Fit first
            best_fit_idx = -1
            min_rem = capacity + 1.0
            for i in range(len(current_bins)):
                rem = capacity - current_loads[i]
                if item_size <= rem + 1e-11:
                    if rem < min_rem:
                        min_rem = rem
                        best_fit_idx = i
            
            if best_fit_idx != -1:
                current_bins[best_fit_idx].append(item_idx)
                current_loads[best_fit_idx] += item_size
                placed = True
            else:
                # Try a 1-for-1 or 1-for-2 swap to make room
                # We look for an item (or two) in another bin that, if moved to a third bin,
                # would leave enough space for our current item.
                # To keep it fast, we just try to swap with a random bin's items.
                possible_bins = list(range(len(current_bins)))
                random.shuffle(possible_bins)
                for b_idx in possible_bins:
                    # Try swapping item_idx with one item from current_bins[b_idx]
                    for i, other_item_idx in enumerate(current_bins[b_idx]):
                        other_size = sizes[other_item_idx]
                        # If we swap, new load of b_idx would be:
                        new_load_b = current_loads[b_idx] - other_size + item_size
                        if new_load_b <= capacity + 1e-11:
                            # Now we must place other_item_idx elsewhere
                            for target_b_idx in range(len(current_bins)):
                                if target_b_idx == b_idx: continue
                                if current_loads[target_b_idx] + other_size <= capacity + 1e-11:
                                    # Swap successful
                                    current_bins[b_idx][i] = item_idx
                                    current_loads[b_idx] = new_load_b
                                    current_bins[target_b_idx].append(other_item_idx)
                                    current_loads[target_b_idx] += other_size
                                    placed = True
                                    break
                        if placed: break
                    if placed: break
            
            if not placed:
                success = False
                break
        
        if success:
            best_bins = current_bins
            best_loads = current_loads
            if len(best_bins) <= theoretical_min:
                break
        else:
            # If elimination failed, try a randomized BFD to jump to a new state
            perturbed_items = sorted(items, key=lambda x: x[0] + random.uniform(-0.02, 0.02), reverse=True)
            new_bins, new_loads = get_bfd_solution(perturbed_items)
            if len(new_bins) < len(best_bins):
                best_bins, best_loads = new_bins, new_loads
            elif len(new_bins) == len(best_bins):
                # Even if count is same, occasionally switch to explore
                if random.random() < 0.3:
                    best_bins, best_loads = new_bins, new_loads

    return best_bins
