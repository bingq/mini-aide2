import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    """
    Solves 1D bin packing using an Iterated Greedy approach.
    Starts with Best Fit Decreasing (BFD), then repeatedly destroys a portion 
    of the solution (removing items from the least-filled bins) and reconstructs 
    it using BFD to try and reduce the total number of bins.
    """
    start_time = time.time()
    n = len(sizes)
    
    def get_bfd_packing(items_to_pack, current_bins=None, current_loads=None):
        """Standard Best Fit Decreasing heuristic."""
        # items_to_pack is a list of (index, size)
        sorted_items = sorted(items_to_pack, key=lambda x: x[1], reverse=True)
        
        res_bins = current_bins if current_bins is not None else []
        res_loads = current_loads if current_loads is not None else []
        
        for idx, s in sorted_items:
            best_bin_idx = -1
            min_slack = capacity + 1.0
            
            for b_idx, load in enumerate(res_loads):
                slack = capacity - load
                if s <= slack + 1e-11:
                    if slack - s < min_slack:
                        min_slack = slack - s
                        best_bin_idx = b_idx
            
            if best_bin_idx != -1:
                res_bins[best_bin_idx].append(idx)
                res_loads[best_bin_idx] += s
            else:
                res_bins.append([idx])
                res_loads.append(s)
        return res_bins, res_loads

    # Initial solution
    all_items = list(enumerate(sizes))
    best_bins, best_loads = get_bfd_packing(all_items)
    best_count = len(best_bins)

    # Iterated Greedy Loop
    iteration = 0
    while time.time() - start_time < time_limit * 0.9:
        iteration += 1
        
        # Destruction phase: Remove items from the k least-filled bins
        # We also randomly remove a few items from other bins to increase diversity
        num_bins_to_destroy = min(max(2, best_count // 10), best_count)
        
        # Sort bin indices by load (ascending)
        sorted_bin_indices = sorted(range(len(best_bins)), key=lambda i: best_loads[i])
        
        target_bin_indices = set(sorted_bin_indices[:num_bins_to_destroy])
        
        remaining_items = []
        keep_bins = []
        keep_loads = []
        
        for i in range(len(best_bins)):
            if i in target_bin_indices:
                for item_idx in best_bins[i]:
                    remaining_items.append((item_idx, sizes[item_idx]))
            else:
                # Occasionally pull an item out of a "kept" bin to shake things up
                new_bin = []
                new_load = 0.0
                for item_idx in best_bins[i]:
                    if random.random() < 0.05: # 5% chance to eject item
                        remaining_items.append((item_idx, sizes[item_idx]))
                    else:
                        new_bin.append(item_idx)
                        new_load += sizes[item_idx]
                
                if new_bin:
                    keep_bins.append(new_bin)
                    keep_loads.append(new_load)
                # if new_bin is empty, it's effectively destroyed
        
        # Reconstruction phase: Re-pack ejected items using BFD
        # Shuffle slightly to explore different BFD ties
        random.shuffle(remaining_items)
        new_bins, new_loads = get_bfd_packing(remaining_items, keep_bins, keep_loads)
        
        # Acceptance: If we found a better or equal solution, keep it
        # (Keeping equal solutions helps explore the search space)
        if len(new_bins) <= best_count:
            best_bins = new_bins
            best_loads = new_loads
            best_count = len(new_bins)

    return best_bins
