import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.perf_counter()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))
    
    # Precompute neighbor lists (K=20 is sufficient for N=300)
    K = min(n - 1, 20)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_nn_tour(n, dist_matrix):
        tour = [0]
        unvisited = np.ones(n, dtype=bool)
        unvisited[0] = False
        curr = 0
        for _ in range(n - 1):
            # Find nearest unvisited neighbor
            dists = dist_matrix[curr]
            next_node = -1
            min_d = float('inf')
            # Faster to iterate over a mask than sorting every time
            for i in range(n):
                if unvisited[i] and dists[i] < min_d:
                    min_d = dists[i]
                    next_node = i
            tour.append(next_node)
            unvisited[next_node] = False
            curr = next_node
        return np.array(tour)

    def optimize_2opt(tour, dist_matrix, neighbors, dlb, end_time):
        n = len(tour)
        pos = np.zeros(n, dtype=int)
        for i in range(n):
            pos[tour[i]] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.perf_counter() > end_time:
                    return tour
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                found_for_u = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # 2-opt gain: d(u, v) + d(u_next, v_next) < d(u, u_next) + d(v, v_next)
                    if dist_matrix[u, v] + dist_matrix[u_next, v_next] < dist_u_unext + dist_matrix[v, v_next]:
                        # Reorder indices for slice reversal
                        idx1, idx2 = i, v_idx
                        if idx1 > idx2:
                            idx1, idx2 = idx2, idx1
                        
                        # Reverse segment tour[idx1+1 : idx2+1]
                        tour[idx1+1 : idx2+1] = tour[idx1+1 : idx2+1][::-1]
                        
                        # Update positions and reset DLB for endpoints
                        for k in range(idx1 + 1, idx2 + 1):
                            node = tour[k]
                            pos[node] = k
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = True
                        found_for_u = True
                        break
                
                if not found_for_u:
                    dlb[u] = True
        return tour

    def double_bridge_perturb(tour):
        n = len(tour)
        # Choose 4 random split points
        pos = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = pos
        # Reconnect as (0..a), (c..d), (b..c), (a..b), (d..n)
        return np.concatenate([tour[:a+1], tour[c+1:d+1], tour[b+1:c+1], tour[a+1:b+1], tour[d+1:]])

    def calc_length(tour, dist_matrix):
        return dist_matrix[tour[:-1], tour[1:]].sum() + dist_matrix[tour[-1], tour[0]]

    # Initial solution
    current_tour = get_nn_tour(n, dist_matrix)
    dlb = np.zeros(n, dtype=bool)
    current_tour = optimize_2opt(current_tour, dist_matrix, neighbors, dlb, start_time + 0.4)
    best_tour = current_tour.copy()
    best_len = calc_length(best_tour, dist_matrix)

    # Iterated Local Search
    while time.perf_counter() - start_time < time_limit - 0.1:
        # Perturb
        perturbed_tour = double_bridge_perturb(best_tour)
        # Local Search
        dlb = np.zeros(n, dtype=bool)
        refined_tour = optimize_2opt(perturbed_tour, dist_matrix, neighbors, dlb, start_time + time_limit - 0.05)
        refined_len = calc_length(refined_tour, dist_matrix)
        
        if refined_len < best_len:
            best_len = refined_len
            best_tour = refined_tour.copy()

    return best_tour.tolist()
