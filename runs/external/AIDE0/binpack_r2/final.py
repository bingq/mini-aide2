import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    """
    Solves 1D bin packing using Best Fit Decreasing (BFD) and a targeted 
    local search to eliminate the least-filled bins.
    """
    start_time = time.time()
    n = len(sizes)
    
    def get_bfd_solution(items_sorted):
        bins = []
        bin_loads = []
        for size, idx in items_sorted:
            best_bin_idx = -1
            min_slack = capacity + 1.0
            for b in range(len(bins)):
                slack = capacity - bin_loads[b]
                if size <= slack + 1e-11:
                    if slack - size < min_slack:
                        min_slack = slack - size
                        best_bin_idx = b
            if best_bin_idx != -1:
                bins[best_bin_idx].append(idx)
                bin_loads[best_bin_idx] += size
            else:
                bins.append([idx])
                bin_loads.append(size)
        return bins, bin_loads

    # Initial BFD solution
    indexed_items = sorted([(sizes[i], i) for i in range(n)], key=lambda x: x[0], reverse=True)
    best_bins, best_loads = get_bfd_solution(indexed_items)
    
    # Local search to reduce bin count
    while time.time() - start_time < time_limit * 0.85:
        # Always target the emptiest bin in the current best solution
        sorted_indices = sorted(range(len(best_bins)), key=lambda i: best_loads[i])
        target_bin_idx = sorted_indices[0]
        
        current_bins = [list(b) for b in best_bins]
        current_loads = list(best_loads)
        
        target_items = current_bins.pop(target_bin_idx)
        target_load = current_loads.pop(target_bin_idx)
        
        # Try to redistribute items from the target bin
        success = True
        for item_idx in target_items:
            item_size = sizes[item_idx]
            placed = False
            
            # 1. Try simple Best Fit into existing bins
            best_fit_idx = -1
            min_slack = capacity + 1.0
            for b in range(len(current_bins)):
                slack = capacity - current_loads[b]
                if item_size <= slack + 1e-11:
                    if slack - item_size < min_slack:
                        min_slack = slack - item_size
                        best_fit_idx = b
            
            if best_fit_idx != -1:
                current_bins[best_fit_idx].append(item_idx)
                current_loads[best_fit_idx] += item_size
                placed = True
            else:
                # 2. Try a 1-for-1 swap to make room
                # Find a bin where swapping item_idx with an existing item allows both to fit
                for b_idx in range(len(current_bins)):
                    for i_in_b, other_idx in enumerate(current_bins[b_idx]):
                        other_size = sizes[other_idx]
                        if other_size > item_size:
                            # If we swap, does item_idx fit?
                            if current_loads[b_idx] - other_size + item_size <= capacity + 1e-11:
                                # Can other_idx fit in any OTHER bin?
                                for b_dest in range(len(current_bins)):
                                    if b_idx == b_dest: continue
                                    if current_loads[b_dest] + other_size <= capacity + 1e-11:
                                        current_bins[b_idx][i_in_b] = item_idx
                                        current_loads[b_idx] += (item_size - other_size)
                                        current_bins[b_dest].append(other_idx)
                                        current_loads[b_dest] += other_size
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
        else:
            # If redistribution fails, try a slightly randomized BFD to find a new starting point
            # Perturb sizes slightly to change sort order
            perturbed_items = sorted(
                [(sizes[i], i) for i in range(n)], 
                key=lambda x: x[0] * (1 + random.uniform(-0.02, 0.02)), 
                reverse=True
            )
            new_bins, new_loads = get_bfd_solution(perturbed_items)
            if len(new_bins) <= len(best_bins):
                best_bins, best_loads = new_bins, new_loads
            
            # If we haven't improved in a while, break to avoid infinite loop
            if time.time() - start_time > time_limit * 0.95:
                break

    return best_bins
