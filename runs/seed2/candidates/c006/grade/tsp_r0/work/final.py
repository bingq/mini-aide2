import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))

    def get_tour_length(tour):
        return dist_matrix[tour[:-1], tour[1:]].sum() + dist_matrix[tour[-1], tour[0]]

    def nearest_neighbor(start_node):
        tour = np.zeros(n, dtype=int)
        tour[0] = start_node
        unvisited = np.ones(n, dtype=bool)
        unvisited[start_node] = False
        curr = start_node
        for i in range(1, n):
            dists = dist_matrix[curr]
            # Mask visited nodes with a large value
            nxt = np.where(unvisited, dists, np.inf).argmin()
            tour[i] = nxt
            unvisited[nxt] = False
            curr = nxt
        return tour

    def fast_2opt(tour, end_time):
        best_tour = np.copy(tour)
        dlb = np.zeros(n, dtype=bool)  # Don't-look bits
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                if time.time() > end_time:
                    return best_tour
                
                if dlb[i]:
                    continue
                
                node_i_prev = best_tour[i - 1]
                node_i = best_tour[i]
                dist_prev_i = dist_matrix[node_i_prev, node_i]
                
                # Vectorized check for all j
                # We want to find j such that:
                # dist(i-1, j) + dist(i, j+1) < dist(i-1, i) + dist(j, j+1)
                js = np.arange(n)
                node_js = best_tour[js]
                node_js_next = best_tour[(js + 1) % n]
                
                gains = (dist_matrix[node_i_prev, node_js] + dist_matrix[node_i, node_js_next]) - \
                        (dist_prev_i + dist_matrix[node_js, node_js_next])
                
                # Mask invalid j (j == i, j == i-1, j == i-2)
                invalid = {i, (i - 1) % n, (i - 2) % n}
                for inv in invalid:
                    gains[inv] = 0
                
                best_j = np.argmin(gains)
                if gains[best_j] < -1e-7:
                    # Perform swap: reverse segment between i and best_j
                    if i <= best_j:
                        best_tour[i:best_j+1] = best_tour[i:best_j+1][::-1]
                    else:
                        # Wrap-around reversal
                        part = np.concatenate([best_tour[i:], best_tour[:best_j+1]])
                        part = part[::-1]
                        split = n - i
                        best_tour[i:] = part[:split]
                        best_tour[:best_j+1] = part[split:]
                    
                    # Reset DLB for nodes involved in the swap
                    dlb[i] = dlb[node_i_prev] = dlb[node_i] = False
                    dlb[node_js[best_j]] = dlb[node_js_next[best_j]] = False
                    improved = True
                else:
                    dlb[i] = True
                    
        return best_tour

    def double_bridge(tour):
        # Standard perturbation for ILS
        n_t = len(tour)
        # Choose 4 segments to swap
        pos = sorted(np.random.choice(range(1, n_t), 3, replace=False))
        i, j, k = pos[0], pos[1], pos[2]
        # A-B-C-D -> A-D-C-B
        return np.concatenate([tour[0:i], tour[k:], tour[j:k], tour[i:j]])

    # Multi-start initialization
    best_tour = None
    best_len = float('inf')
    # Use more starts for smaller N
    num_starts = 5 if n < 150 else 3
    
    for s in range(min(n, num_starts)):
        init_tour = nearest_neighbor(s)
        init_tour = fast_2opt(init_tour, start_time + time_limit * 0.25)
        init_len = get_tour_length(init_tour)
        if init_len < best_len:
            best_len = init_len
            best_tour = init_tour

    current_tour = np.copy(best_tour)
    current_len = best_len
    
    # ILS Loop with Simulated Annealing acceptance
    initial_temp = best_len * 0.01 / np.log(2)
    temp = initial_temp
    
    while time.time() - start_time < time_limit * 0.92:
        perturbed = double_bridge(current_tour)
        candidate = fast_2opt(perturbed, start_time + time_limit * 0.96)
        candidate_len = get_tour_length(candidate)
        
        if candidate_len < current_len:
            current_tour = np.copy(candidate)
            current_len = candidate_len
            if candidate_len < best_len:
                best_tour = np.copy(candidate)
                best_len = candidate_len
        else:
            # Acceptance probability for SA
            if np.random.rand() < np.exp((current_len - candidate_len) / temp):
                current_tour = np.copy(candidate)
                current_len = candidate_len
        
        # Cooling schedule
        temp *= 0.985

    return best_tour.tolist()
