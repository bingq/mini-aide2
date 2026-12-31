import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    start_time = time.time()
    n = len(sizes)
    
    def get_bfd_packing(items_to_pack, initial_bins=None, initial_loads=None):
        """Best Fit Decreasing heuristic."""
        # items_to_pack is a list of (size, original_index)
        sorted_items = sorted(items_to_pack, key=lambda x: x[0], reverse=True)
        bins = initial_bins if initial_bins is not None else []
        loads = initial_loads if initial_loads is not None else []
        
        for s, idx in sorted_items:
            best_bin = -1
            min_remainder = capacity + 1.0
            for b in range(len(bins)):
                remainder = capacity - (loads[b] + s)
                if remainder >= -1e-11 and remainder < min_remainder:
                    best_bin = b
                    min_remainder = remainder
            
            if best_bin != -1:
                bins[best_bin].append(idx)
                loads[best_bin] += s
            else:
                bins.append([idx])
                loads.append(s)
        return bins, loads

    # Initial solution using BFD
    all_items = [(sizes[i], i) for i in range(n)]
    best_bins, best_loads = get_bfd_packing(all_items)
    best_count = len(best_bins)

    # Local Search / LNS
    iteration = 0
    while time.time() - start_time < time_limit - 0.05:
        iteration += 1
        
        # Strategy: Try to eliminate the bin(s) with the smallest load
        # Sort bins by load
        indexed_bins = sorted(range(len(best_bins)), key=lambda i: best_loads[i])
        
        # Number of bins to "destroy" (empty completely)
        num_destroy = 1 if iteration % 5 != 0 else 2
        num_destroy = min(num_destroy, len(best_bins))
        
        target_bin_indices = set(indexed_bins[:num_destroy])
        
        # Also remove some random items from other bins to create space
        items_to_repack = []
        remaining_bins = []
        remaining_loads = []
        
        for i in range(len(best_bins)):
            if i in target_bin_indices:
                for item_idx in best_bins[i]:
                    items_to_repack.append((sizes[item_idx], item_idx))
            else:
                # Keep most items, but randomly remove a few to create holes
                keep_items = []
                b_load = 0.0
                for item_idx in best_bins[i]:
                    if random.random() < 0.15: # 15% chance to remove item
                        items_to_repack.append((sizes[item_idx], item_idx))
                    else:
                        keep_items.append(item_idx)
                        b_load += sizes[item_idx]
                if keep_items:
                    remaining_bins.append(keep_items)
                    remaining_loads.append(b_load)
                else:
                    # If bin became empty, it's effectively destroyed
                    pass

        # Re-pack the collected items using randomized Best Fit
        # Randomize the order of items of similar size slightly
        items_to_repack.sort(key=lambda x: x[0], reverse=True)
        for j in range(len(items_to_repack) - 1):
            if random.random() < 0.2:
                items_to_repack[j], items_to_repack[j+1] = items_to_repack[j+1], items_to_repack[j]
        
        new_bins, new_loads = get_bfd_packing(items_to_repack, remaining_bins, remaining_loads)
        
        # Acceptance criteria
        if len(new_bins) < best_count:
            best_bins, best_loads = new_bins, new_loads
            best_count = len(new_bins)
        elif len(new_bins) == best_count:
            # Tie-breaker: prefer solutions where the emptiest bin is even emptier
            if min(new_loads) < min(best_loads):
                best_bins, best_loads = new_bins, new_loads

    return best_bins
