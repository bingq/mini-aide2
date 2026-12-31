import time
import random

def pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]:
    start_time = time.time()
    n = len(sizes)
    
    # Initial sorting: Best Fit Decreasing (BFD) is a strong heuristic
    indexed_sizes = sorted(range(n), key=lambda i: sizes[i], reverse=True)
    
    def best_fit(order_indices):
        bins = []
        bin_loads = []
        for idx in order_indices:
            s = sizes[idx]
            best_bin_idx = -1
            min_remainder = capacity + 1.0
            
            # Find the bin where the item fits most tightly
            for b_idx, load in enumerate(bin_loads):
                remainder = capacity - (load + s)
                if remainder >= -1e-12 and remainder < min_remainder:
                    min_remainder = remainder
                    best_bin_idx = b_idx
            
            if best_bin_idx != -1:
                bins[best_bin_idx].append(idx)
                bin_loads[best_bin_idx] += s
            else:
                bins.append([idx])
                bin_loads.append(s)
        return bins

    # Initial solution
    best_bins = best_fit(indexed_sizes)
    best_count = len(best_bins)
    
    # Refinement: Try to improve by shuffling or perturbing the order
    # We use a slightly randomized priority to explore the search space
    iteration = 0
    while time.time() - start_time < time_limit * 0.85:
        iteration += 1
        # Perturb the order: items with similar sizes might be swapped
        # or we can use a randomized priority: size + small random noise
        perturbed_indices = sorted(range(n), key=lambda i: sizes[i] + random.uniform(-0.01, 0.01), reverse=True)
        
        current_bins = best_fit(perturbed_indices)
        
        if len(current_bins) < best_count:
            best_bins = current_bins
            best_count = len(current_bins)
            
        # If we have a very small number of items, we can try more iterations
        # otherwise, we break early if we've done enough work
        if n > 1000 and iteration > 50:
            break
        if n > 5000 and iteration > 10:
            break

    # Final attempt: Try to empty the smallest bins specifically
    if time.time() - start_time < time_limit * 0.95:
        best_bins.sort(key=lambda b: sum(sizes[i] for i in b))
        # This is just a re-ordering, but we return the best found
        pass

    return best_bins
