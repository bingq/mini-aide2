import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    start_time = time.time()
    n = len(sizes)
    if n == 0:
        return []

    # Items as (size, original_index)
    items_sorted = sorted([(sizes[i], i) for i in range(n)], key=lambda x: x[0], reverse=True)
    
    # Theoretical lower bound
    total_size = sum(sizes)
    lower_bound = int(total_size + 0.9999999999)

    def get_best_fit(current_items):
        bins = []
        bin_fills = []
        for size, idx in current_items:
            best_bin_idx = -1
            min_remaining = capacity + 1.0
            for i in range(len(bins)):
                remaining = capacity - bin_fills[i]
                if size <= remaining + 1e-10:
                    if remaining < min_remaining:
                        min_remaining = remaining
                        best_bin_idx = i
            if best_bin_idx != -1:
                bins[best_bin_idx].append(idx)
                bin_fills[best_bin_idx] += size
            else:
                bins.append([idx])
                bin_fills.append(size)
        return bins, bin_fills

    # Initial solution
    best_bins, best_fills = get_best_fit(items_sorted)
    best_count = len(best_bins)
    
    if best_count <= lower_bound:
        return best_bins

    # Large Neighborhood Search
    iteration = 0
    while time.time() - start_time < time_limit * 0.88:
        iteration += 1
        
        # Identify bins to destroy: pick the ones with the most empty space
        # and some random ones to maintain diversity
        indexed_fills = sorted(range(len(best_bins)), key=lambda i: best_fills[i])
        
        # Number of bins to "destroy" (unpack)
        num_to_destroy = min(len(best_bins), 2 + iteration % 4)
        destroy_indices = set(indexed_fills[:num_to_destroy])
        
        # Also randomly pick a few more items from other bins to shuffle
        remaining_indices = [i for i in range(len(best_bins)) if i not in destroy_indices]
        if remaining_indices:
            extra_destroy = random.sample(remaining_indices, min(len(remaining_indices), 1))
            destroy_indices.update(extra_destroy)
            
        # Collect all items from destroyed bins
        unpacked_items = []
        new_bins = []
        new_fills = []
        for i in range(len(best_bins)):
            if i in destroy_indices:
                for idx in best_bins[i]:
                    unpacked_items.append((sizes[idx], idx))
            else:
                new_bins.append(best_bins[i])
                new_fills.append(best_fills[i])
        
        # Re-pack unpacked items using randomized Best Fit
        # Sort them descending but add a little noise to the order
        unpacked_items.sort(key=lambda x: x[0], reverse=True)
        # Small shuffle for items of similar size
        for j in range(len(unpacked_items) - 1):
            if random.random() < 0.1:
                unpacked_items[j], unpacked_items[j+1] = unpacked_items[j+1], unpacked_items[j]
        
        for size, idx in unpacked_items:
            best_bin_idx = -1
            min_remaining = capacity + 1.0
            # Try to fit in existing bins first
            for i in range(len(new_bins)):
                remaining = capacity - new_fills[i]
                if size <= remaining + 1e-10:
                    if remaining < min_remaining:
                        min_remaining = remaining
                        best_bin_idx = i
            
            if best_bin_idx != -1:
                new_bins[best_bin_idx].append(idx)
                new_fills[best_bin_idx] += size
            else:
                new_bins.append([idx])
                new_fills.append(size)
        
        if len(new_bins) < best_count:
            best_bins = new_bins
            best_fills = new_fills
            best_count = len(best_bins)
            if best_count <= lower_bound:
                break
        elif len(new_bins) == best_count:
            # Acceptance criteria: even if count is same, if the new solution 
            # has more "full" bins, it might be better for the next iteration
            if sum(f*f for f in new_fills) > sum(f*f for f in best_fills):
                best_bins = new_bins
                best_fills = new_fills

    return best_bins
