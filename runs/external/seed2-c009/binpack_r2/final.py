import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    start_time = time.time()
    n = len(sizes)
    
    def get_bfd(indexed_items):
        bins = []
        bin_loads = []
        for idx, size in indexed_items:
            best_bin = -1
            min_remainder = capacity + 1.0
            for i, load in enumerate(bin_loads):
                rem = capacity - (load + size)
                if rem >= -1e-11 and rem < min_remainder:
                    min_remainder = rem
                    best_bin = i
            if best_bin != -1:
                bins[best_bin].append(idx)
                bin_loads[best_bin] += size
            else:
                bins.append([idx])
                bin_loads.append(size)
        return bins, bin_loads

    # Initial solution: Standard BFD
    items = sorted(enumerate(sizes), key=lambda x: x[1], reverse=True)
    best_bins, best_loads = get_bfd(items)
    
    def get_score(loads):
        # Maximizing sum of squares of loads pushes bins to be full or empty
        return sum(l*l for l in loads)

    current_bins = [list(b) for b in best_bins]
    current_loads = list(best_loads)
    
    while time.time() - start_time < time_limit - 0.05:
        # 1. Local Search: Try to increase variance of loads
        improved = True
        while improved and time.time() - start_time < time_limit - 0.05:
            improved = False
            # Try moving an item from a less-full bin to a more-full bin
            # or swapping to increase variance
            for i in range(len(current_bins)):
                for j in range(len(current_bins)):
                    if i == j: continue
                    
                    # Try moving one item from i to j
                    for idx_in_i, item_idx in enumerate(current_bins[i]):
                        s = sizes[item_idx]
                        if current_loads[j] + s <= capacity + 1e-11:
                            old_score = current_loads[i]**2 + current_loads[j]**2
                            new_score = (current_loads[i]-s)**2 + (current_loads[j]+s)**2
                            if new_score > old_score + 1e-9:
                                # Execute move
                                current_bins[j].append(current_bins[i].pop(idx_in_i))
                                current_loads[i] -= s
                                current_loads[j] += s
                                improved = True
                                break
                    if improved: break
                    
                    # Try swapping one item from i with one from j
                    for idx_in_i, item_i in enumerate(current_bins[i]):
                        for idx_in_j, item_j in enumerate(current_bins[j]):
                            si, sj = sizes[item_i], sizes[item_j]
                            if si == sj: continue
                            if current_loads[i] - si + sj <= capacity + 1e-11 and \
                               current_loads[j] - sj + si <= capacity + 1e-11:
                                old_score = current_loads[i]**2 + current_loads[j]**2
                                new_score = (current_loads[i]-si+sj)**2 + (current_loads[j]-sj+si)**2
                                if new_score > old_score + 1e-9:
                                    current_bins[i][idx_in_i], current_bins[j][idx_in_j] = item_j, item_i
                                    current_loads[i] = current_loads[i] - si + sj
                                    current_loads[j] = current_loads[j] - sj + si
                                    improved = True
                                    break
                        if improved: break
                if improved: break
            
            # Remove empty bins
            if any(l < 1e-11 for l in current_loads):
                new_bins = [b for b in current_bins if len(b) > 0]
                new_loads = [l for l in current_loads if l > 1e-11]
                current_bins, current_loads = new_bins, new_loads
                improved = True

        # Update global best
        if len(current_bins) < len(best_bins):
            best_bins = [list(b) for b in current_bins]
            best_loads = list(current_loads)
        
        # 2. Perturbation / Random Restart
        # Shuffle items slightly and re-run BFD to explore new areas
        perturbed_items = []
        for idx, s in enumerate(sizes):
            # Add small random noise to the sort key
            noise = s * (1.0 + (random.random() - 0.5) * 0.1)
            perturbed_items.append((idx, noise))
        
        perturbed_items.sort(key=lambda x: x[1], reverse=True)
        new_input = [(idx, sizes[idx]) for idx, _ in perturbed_items]
        current_bins, current_loads = get_bfd(new_input)
        
        if len(current_bins) < len(best_bins):
            best_bins = [list(b) for b in current_bins]
            best_loads = list(current_loads)

    return best_bins
