import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    """
    Implements Best Fit Decreasing (BFD) followed by an enhanced local search
    targeting bin elimination and sum-of-squares maximization with shaking.
    """
    start_time = time.time()
    n = len(sizes)
    if n == 0:
        return []

    # 1. Initial Solution: Best Fit Decreasing (BFD)
    indices = sorted(range(n), key=lambda i: sizes[i], reverse=True)
    bins = []
    bin_loads = []

    for idx in indices:
        s = sizes[idx]
        best_bin_idx = -1
        min_remaining = capacity + 1e-11
        
        for b_idx, load in enumerate(bin_loads):
            remaining = capacity - load
            if s <= remaining + 1e-11:
                if remaining < min_remaining:
                    min_remaining = remaining
                    best_bin_idx = b_idx
        
        if best_bin_idx != -1:
            bins[best_bin_idx].append(idx)
            bin_loads[best_bin_idx] += s
        else:
            bins.append([idx])
            bin_loads.append(s)

    def get_score(loads):
        return sum(l*l for l in loads)

    current_score = get_score(bin_loads)
    
    # 2. Local Search
    # Use a safety margin for the time limit.
    while time.time() - start_time < time_limit * 0.92:
        num_bins = len(bins)
        if num_bins <= 1:
            break
            
        # Strategy A: Targeted Bin Elimination
        # Try to eliminate one of the smallest bins.
        potential_targets = sorted(range(num_bins), key=lambda i: bin_loads[i])[:3]
        eliminated = False
        for smallest_bin_idx in potential_targets:
            target_items = sorted(bins[smallest_bin_idx], key=lambda i: sizes[i], reverse=True)
            temp_bins = [list(b) for i, b in enumerate(bins) if i != smallest_bin_idx]
            temp_loads = [l for i, l in enumerate(bin_loads) if i != smallest_bin_idx]
            
            all_moved = True
            for item_idx in target_items:
                s = sizes[item_idx]
                best_fit_idx = -1
                min_rem = capacity + 1.0
                for b_idx, load in enumerate(temp_loads):
                    rem = capacity - load
                    if s <= rem + 1e-11:
                        if rem < min_rem:
                            min_rem = rem
                            best_fit_idx = b_idx
                
                if best_fit_idx != -1:
                    temp_bins[best_fit_idx].append(item_idx)
                    temp_loads[best_fit_idx] += s
                else:
                    all_moved = False
                    break
            
            if all_moved:
                bins = temp_bins
                bin_loads = temp_loads
                current_score = get_score(bin_loads)
                eliminated = True
                break
        
        if eliminated:
            continue

        # Strategy B: Random Move/Swap to maximize sum of squares
        idx1, idx2 = random.sample(range(num_bins), 2)
        
        moved = False
        # Try moving an item from bin1 to bin2
        for i, item_idx in enumerate(bins[idx1]):
            s = sizes[item_idx]
            if bin_loads[idx2] + s <= capacity + 1e-11:
                new_l1, new_l2 = bin_loads[idx1] - s, bin_loads[idx2] + s
                new_score = current_score - (bin_loads[idx1]**2 + bin_loads[idx2]**2) + (new_l1**2 + new_l2**2)
                # Accept if better or with a small probability if equal (shaking)
                if new_score > current_score + 1e-9 or (abs(new_score - current_score) < 1e-9 and random.random() < 0.1):
                    bins[idx2].append(bins[idx1].pop(i))
                    bin_loads[idx1], bin_loads[idx2] = new_l1, new_l2
                    current_score = new_score
                    moved = True
                    break
        if moved: continue

        # Try swapping an item from bin1 with an item from bin2
        swapped = False
        for i, item1 in enumerate(bins[idx1]):
            for j, item2 in enumerate(bins[idx2]):
                s1, s2 = sizes[item1], sizes[item2]
                new_l1, new_l2 = bin_loads[idx1] - s1 + s2, bin_loads[idx2] - s2 + s1
                if new_l1 <= capacity + 1e-11 and new_l2 <= capacity + 1e-11:
                    new_score = current_score - (bin_loads[idx1]**2 + bin_loads[idx2]**2) + (new_l1**2 + new_l2**2)
                    if new_score > current_score + 1e-9:
                        bins[idx1][i], bins[idx2][j] = item2, item1
                        bin_loads[idx1], bin_loads[idx2] = new_l1, new_l2
                        current_score = new_score
                        swapped = True
                        break
            if swapped: break
            
        # Strategy C: 2-for-1 swap (if bin1 has at least 2 items)
        if not swapped and len(bins[idx1]) >= 2:
            for i in range(len(bins[idx1])):
                for j in range(i + 1, len(bins[idx1])):
                    for k in range(len(bins[idx2])):
                        idx_a, idx_b = bins[idx1][i], bins[idx1][j]
                        idx_c = bins[idx2][k]
                        s_ab = sizes[idx_a] + sizes[idx_b]
                        s_c = sizes[idx_c]
                        new_l1 = bin_loads[idx1] - s_ab + s_c
                        new_l2 = bin_loads[idx2] - s_c + s_ab
                        if new_l1 <= capacity + 1e-11 and new_l2 <= capacity + 1e-11:
                            new_score = current_score - (bin_loads[idx1]**2 + bin_loads[idx2]**2) + (new_l1**2 + new_l2**2)
                            if new_score > current_score + 1e-9:
                                item_c = bins[idx2].pop(k)
                                item_b = bins[idx1].pop(j)
                                item_a = bins[idx1].pop(i)
                                bins[idx1].append(item_c)
                                bins[idx2].extend([item_a, item_b])
                                bin_loads[idx1], bin_loads[idx2] = new_l1, new_l2
                                current_score = new_score
                                swapped = True
                                break
                    if swapped: break

    return bins
