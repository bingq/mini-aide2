import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))

    # Precompute candidate list (nearest neighbors)
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        curr = 0
        tour = [curr]
        unvisited = set(range(1, n))
        while unvisited:
            next_node = min(unvisited, key=lambda x: dist_matrix[curr, x])
            tour.append(next_node)
            unvisited.remove(next_node)
            curr = next_node
        return tour

    def two_opt(tour, dlb):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist_matrix[u, u_next]
                
                found_for_u = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # 2-opt gain: (d(u,v) + d(u_next, v_next)) - (d(u, u_next) + d(v, v_next))
                    if dist_matrix[u, v] + dist_matrix[u_next, v_next] < d_u_unext + dist_matrix[v, v_next] - 1e-9:
                        # Standardize indices for reversal: reverse segment between i+1 and v_idx
                        idx1, idx2 = i + 1, v_idx
                        if idx1 > idx2:
                            # Handle wrap-around by rotating or simple slice reversal
                            tour[:] = tour[idx1:] + tour[:idx1]
                            for k, node in enumerate(tour): pos[node] = k
                            idx1, idx2 = 0, (v_idx - i - 1 + n) % n
                        
                        tour[idx1 : idx2 + 1] = tour[idx1 : idx2 + 1][::-1]
                        for k in range(idx1, idx2 + 1):
                            pos[tour[k]] = k
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = True
                        found_for_u = True
                        break
                
                if not found_for_u:
                    dlb[u] = True
                
                if time.time() - start_time > time_limit * 0.9:
                    return tour
        return tour

    def double_bridge_kick(tour):
        size = n // 4
        a = np.random.randint(1, size)
        b = a + np.random.randint(1, size)
        c = b + np.random.randint(1, size)
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial Solution
    best_tour = nearest_neighbor()
    dlb = [False] * n
    best_tour = two_opt(best_tour, dlb)
    best_len = get_tour_length(best_tour)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.85:
        curr_tour = double_bridge_kick(best_tour)
        dlb = [False] * n
        curr_tour = two_opt(curr_tour, dlb)
        curr_len = get_tour_length(curr_tour)
        
        if curr_len < best_len:
            best_tour = curr_tour
            best_len = curr_len

    return best_tour
