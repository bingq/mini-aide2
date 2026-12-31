import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    start_time = time.time()
    n = len(sizes)
    if n == 0:
        return []

    # Initial solution: First Fit Decreasing (FFD)
    # Sort indices by size descending
    indices = sorted(range(n), key=lambda i: sizes[i], reverse=True)
    
    def first_fit(item_indices):
        bins = []
        bin_loads = []
        for idx in item_indices:
            s = sizes[idx]
            placed = False
            for b_idx in range(len(bins)):
                if bin_loads[b_idx] + s <= capacity + 1e-11:
                    bins[b_idx].append(idx)
                    bin_loads[b_idx] += s
                    placed = True
                    break
            if not placed:
                bins.append([idx])
                bin_loads.append(s)
        return bins, bin_loads

    best_bins, best_loads = first_fit(indices)
    
    # Refinement: Iterative Bin Squeezing
    # Target the emptiest bins and try to redistribute their items
    iteration = 0
    while time.time() - start_time < time_limit * 0.9:
        iteration += 1
        # Sort bins by load ascending
        num_bins = len(best_bins)
        sorted_indices = sorted(range(num_bins), key=lambda i: best_loads[i])
        
        improved = False
        for target_idx in sorted_indices:
            if time.time() - start_time > time_limit * 0.95:
                break
                
            # Try to empty the target_idx bin
            target_items = best_bins[target_idx]
            remaining_bins = [best_bins[i] for i in range(num_bins) if i != target_idx]
            remaining_loads = [best_loads[i] for i in range(num_bins) if i != target_idx]
            
            # Try to place each item from the target bin into other bins
            temp_bins = [list(b) for b in remaining_bins]
            temp_loads = list(remaining_loads)
            
            successfully_moved = 0
            for item_idx in target_items:
                s = sizes[item_idx]
                # Try First Fit or Best Fit logic
                best_fit_idx = -1
                min_slack = capacity + 1.0
                for b_idx, load in enumerate(temp_loads):
                    slack = capacity - load
                    if s <= slack + 1e-11:
                        if slack < min_slack:
                            min_slack = slack
                            best_fit_idx = b_idx
                
                if best_fit_idx != -1:
                    temp_bins[best_fit_idx].append(item_idx)
                    temp_loads[best_fit_idx] += s
                    successfully_moved += 1
                else:
                    # Try a swap: can we swap item_idx with a smaller item in another bin?
                    # This is a simple 1-to-1 swap to make space
                    found_swap = False
                    for b_idx, load in enumerate(temp_loads):
                        for ii, other_item_idx in enumerate(temp_bins[b_idx]):
                            diff = sizes[other_item_idx] - s
                            if diff > 0 and load - diff + 1e-11 <= capacity:
                                # If we swap, does the other_item_idx fit elsewhere?
                                # To keep it simple, we only swap if it helps significantly
                                # or just try to move the ejected item later.
                                pass # Complex swaps skipped for speed
                    break
            
            if successfully_moved == len(target_items):
                best_bins = temp_bins
                best_loads = temp_loads
                improved = True
                break
        
        if not improved:
            # Perturb: Shuffle items in the 3 smallest bins and re-run FFD on them
            if len(best_bins) > 3:
                sorted_indices = sorted(range(len(best_bins)), key=lambda i: best_loads[i])
                small_indices = []
                for i in range(min(5, len(sorted_indices))):
                    small_indices.extend(best_bins[sorted_indices[i]])
                
                random.shuffle(small_indices)
                # Re-pack only these items into the same number of bins or fewer
                # Actually, simpler: shuffle a few items and re-run FFD
                new_order = list(indices)
                a, b = random.sample(range(n), 2)
                new_order[a], new_order[b] = new_order[b], new_order[a]
                new_bins, new_loads = first_fit(new_order)
                if len(new_bins) <= len(best_bins):
                    # Favor higher variance in loads to make emptying bins easier
                    if len(new_bins) < len(best_bins) or sum(l*l for l in new_loads) > sum(l*l for l in best_loads):
                        best_bins, best_loads = new_bins, new_loads
                        indices = new_order
            else:
                break # Very few bins, hard to improve

    return best_bins
