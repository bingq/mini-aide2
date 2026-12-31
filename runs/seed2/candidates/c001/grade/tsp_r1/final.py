import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist = np.sqrt(np.sum((points[:, None] - points[None, :])**2, axis=-1))

    def get_tour_length(t):
        return dist[t[:-1], t[1:]].sum() + dist[t[-1], t[0]]

    # Initial solution: Nearest Neighbor
    def nearest_neighbor():
        unvisited = list(range(1, n))
        tour = [0]
        curr = 0
        while unvisited:
            dists = dist[curr, unvisited]
            idx = np.argmin(dists)
            curr = unvisited.pop(idx)
            tour.append(curr)
        return np.array(tour)

    def two_opt_vectorized(tour, best_len):
        improved = True
        iteration_count = 0
        while improved:
            improved = False
            iteration_count += 1
            # Check time every few iterations to reduce overhead
            if iteration_count % 4 == 0 and time.time() - start_time > time_limit * 0.95:
                return tour, best_len
            
            for i in range(n - 2):
                u, v = tour[i], tour[i+1]
                js = np.arange(i + 2, n)
                ks = (js + 1) % n
                
                # Vectorized delta calculation
                deltas = (dist[u, tour[js]] + dist[v, tour[ks]]) - (dist[u, v] + dist[tour[js], tour[ks]])
                best_j_idx = np.argmin(deltas)
                
                if deltas[best_j_idx] < -1e-7:
                    j = js[best_j_idx]
                    tour[i+1 : j+1] = tour[i+1 : j+1][::-1]
                    best_len += deltas[best_j_idx]
                    improved = True
        return tour, best_len

    def double_bridge_kick(tour):
        indices = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = indices
        # Segments: [0:a], [a:b], [b:c], [c:]
        # Reorder to: [0:a], [c:], [b:c], [a:b]
        return np.concatenate([tour[0:a], tour[c:], tour[b:c], tour[a:b]])

    # Main ILS Loop
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = two_opt_vectorized(current_tour, current_len)
    
    best_tour = current_tour.copy()
    best_len = current_len

    while time.time() - start_time < time_limit * 0.9:
        # Perturb
        kicked_tour = double_bridge_kick(current_tour)
        kicked_len = get_tour_length(kicked_tour)
        
        # Local Search
        new_tour, new_len = two_opt_vectorized(kicked_tour, kicked_len)
        
        # Acceptance Criterion: Accept if better, or if not much worse than best
        if new_len < best_len:
            best_tour, best_len = new_tour.copy(), new_len
            current_tour, current_len = new_tour, new_len
        elif new_len < best_len * 1.01:
            current_tour, current_len = new_tour, new_len
        else:
            # Occasionally reset to best to stabilize
            if np.random.random() < 0.2:
                current_tour, current_len = best_tour.copy(), best_len

    return best_tour.tolist()
