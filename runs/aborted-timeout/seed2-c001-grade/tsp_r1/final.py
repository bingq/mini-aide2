import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))

    def get_tour_length(tour):
        return dist_matrix[tour, np.roll(tour, -1)].sum()

    def nearest_neighbor():
        unvisited = list(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            dists = dist_matrix[current, unvisited]
            idx = np.argmin(dists)
            next_node = unvisited.pop(idx)
            tour.append(next_node)
            current = next_node
        return np.array(tour)

    def fast_2opt(tour, current_len, deadline):
        best_tour = tour.copy()
        best_len = current_len
        
        improved = True
        dlb = np.zeros(n, dtype=bool) # Don't Look Bits
        
        while improved:
            improved = False
            for i in range(n):
                if dlb[i]:
                    continue
                
                if time.time() > deadline:
                    return best_tour, best_len
                
                a = best_tour[i]
                b = best_tour[(i + 1) % n]
                
                # Vectorized search for an improving swap
                # We want to replace (a,b) and (c,d) with (a,c) and (b,d)
                # This reverses the segment between b and c
                js = np.arange(n)
                cs = best_tour[js]
                ds = best_tour[(js + 1) % n]
                
                # Valid 2-opt indices: j must not be i, i-1, or i+1
                # To avoid reversing the whole tour or single edges
                mask = (js != i) & (js != (i - 1) % n) & (js != (i + 1) % n)
                
                deltas = (dist_matrix[a, cs] + dist_matrix[b, ds]) - \
                         (dist_matrix[a, b] + dist_matrix[cs, ds])
                
                # Only consider valid swaps with a significant improvement
                valid_deltas = deltas[mask]
                if len(valid_deltas) > 0:
                    best_j_idx = np.argmin(valid_deltas)
                    if valid_deltas[best_j_idx] < -1e-7:
                        j = js[mask][best_j_idx]
                        
                        # Reverse segment
                        if i < j:
                            best_tour[i+1:j+1] = best_tour[i+1:j+1][::-1]
                        else:
                            # Wrap around case
                            part = np.concatenate([best_tour[i+1:], best_tour[:j+1]])
                            part = part[::-1]
                            split = n - (i + 1)
                            best_tour[i+1:] = part[:split]
                            best_tour[:j+1] = part[split:]
                            
                        best_len += valid_deltas[best_j_idx]
                        improved = True
                        dlb[i] = dlb[(i+1)%n] = dlb[j] = dlb[(j+1)%n] = False
                    else:
                        dlb[i] = True
            if not improved:
                break
        return best_tour, best_len

    def double_bridge(tour):
        # 4-opt move that is not reducible to 2-opt moves
        pos = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = pos[0], pos[1], pos[2]
        return np.concatenate([tour[:i], tour[k:], tour[j:k], tour[i:j]])

    deadline = start_time + time_limit * 0.95
    
    # Initial solution
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = fast_2opt(current_tour, current_len, deadline)
    
    overall_best_tour = current_tour.copy()
    overall_best_len = current_len

    # ILS Loop
    while time.time() < deadline:
        # Perturb
        perturbed = double_bridge(current_tour)
        p_len = get_tour_length(perturbed)
        
        # Local Search
        candidate_tour, candidate_len = fast_2opt(perturbed, p_len, deadline)
        
        # Acceptance Criterion
        if candidate_len < current_len:
            current_tour, current_len = candidate_tour, candidate_len
            if current_len < overall_best_len:
                overall_best_len = current_len
                overall_best_tour = current_tour.copy()
        elif np.random.random() < 0.02: # Acceptance probability for diversification
            current_tour, current_len = candidate_tour, candidate_len

    return overall_best_tour.tolist()
