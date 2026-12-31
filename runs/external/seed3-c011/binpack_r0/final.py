import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    """
    Solves 1D bin packing using Best Fit Decreasing (BFD) followed by 
    targeted bin elimination and randomized priority search.
    """
    start_time = time.time()
    n = len(sizes)
    if n == 0:
        return []

    def get_bfd(items_with_indices):
        """Standard Best Fit Decreasing heuristic."""
        bins = []
        bin_loads = []
        for s, idx in items_with_indices:
            best_bin_idx = -1
            min_residual = capacity + 1.0
            
            for i in range(len(bin_loads)):
                residual = capacity - bin_loads[i]
                if s <= residual + 1e-11:
                    if residual < min_residual:
                        min_residual = residual
                        best_bin_idx = i
            
            if best_bin_idx != -1:
                bins[best_bin_idx].append(idx)
                bin_loads[best_bin_idx] += s
            else:
                bins.append([idx])
                bin_loads.append(s)
        return bins, bin_loads

    # Initial Solution
    indexed_items = sorted([(sizes[i], i) for i in range(n)], key=lambda x: x[0], reverse=True)
    best_bins, best_loads = get_bfd(indexed_items)
    
    lower_bound = int(sum(sizes) / capacity + 0.999999999)
    if len(best_bins) <= lower_bound:
        return best_bins

    # Refinement Loop
    while time.time() - start_time < time_limit * 0.90:
        # Strategy 1: Targeted Bin Elimination
        # Try to eliminate the bin with the smallest load
        min_idx = min(range(len(best_loads)), key=lambda i: best_loads[i])
        target_items = sorted(best_bins[min_idx][:], key=lambda x: sizes[x], reverse=True)
        
        temp_bins = [b[:] for i, b in enumerate(best_bins) if i != min_idx]
        temp_loads = [l for i, l in enumerate(best_loads) if i != min_idx]
        
        remaining = []
        for item_idx in target_items:
            s = sizes[item_idx]
            # Best Fit placement
            best_b = -1
            min_res = capacity + 1.0
            for i in range(len(temp_bins)):
                res = capacity - temp_loads[i]
                if s <= res + 1e-11:
                    if res < min_res:
                        min_res = res
                        best_b = i
            
            if best_b != -1:
                temp_bins[best_b].append(item_idx)
                temp_loads[best_b] += s
            else:
                # Try a simple swap to see if we can fit it
                swapped = False
                for i in range(len(temp_bins)):
                    for j, other_item_idx in enumerate(temp_bins[i]):
                        # If we swap item_idx with other_item_idx, does it fit?
                        # And is the new residual space in bin i better?
                        new_load = temp_loads[i] - sizes[other_item_idx] + s
                        if new_load <= capacity + 1e-11:
                            # We must also be able to place the ejected item somewhere else
                            # For simplicity, we just put it in 'remaining'
                            ejected_item = temp_bins[i].pop(j)
                            temp_bins[i].append(item_idx)
                            temp_loads[i] = new_load
                            remaining.append(ejected_item)
                            swapped = True
                            break
                    if swapped: break
                if not swapped:
                    remaining.append(item_idx)
        
        # If we have items left, try to pack them into new bins (should not happen if we want to reduce count)
        # but here we just check if we actually reduced the bin count
        if not remaining:
            best_bins, best_loads = temp_bins, temp_loads
            if len(best_bins) <= lower_bound:
                break
            continue

        # Strategy 2: Randomized BFD Restart
        # Perturb the sorting order slightly to explore neighbors
        perturbed_items = sorted(
            [(sizes[i], i) for i in range(n)], 
            key=lambda x: x[0] + random.uniform(-0.015, 0.015), 
            reverse=True
        )
        
        new_bins, new_loads = get_bfd(perturbed_items)
        
        if len(new_bins) < len(best_bins):
            best_bins, best_loads = new_bins, new_loads
        elif len(new_bins) == len(best_bins):
            # Tie-break: prefer solutions where the smallest bin is easier to eliminate
            if min(new_loads) < min(best_loads):
                best_bins, best_loads = new_bins, new_loads

    return best_bins
