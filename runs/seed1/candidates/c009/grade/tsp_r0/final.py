import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))

    # Precompute candidate lists (20 nearest neighbors)
    k_neighbors = min(n - 1, 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors + 1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    # Initial tour: Nearest Neighbor
    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            next_node = min(unvisited, key=lambda x: dist_matrix[current, x])
            unvisited.remove(next_node)
            tour.append(next_node)
            current = next_node
        return tour

    def two_opt(tour, dlb):
        tour_len = len(tour)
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
                
                improved_u = False
                # Check candidates for 2-opt
                for v in candidates[u]:
                    # Two possible edges to break: (u, next_u) and (v, next_v)
                    # Or (prev_u, u) and (v, next_v), etc.
                    # Standard 2-opt: check edge (u, tour[(i+1)%n]) and (v, tour[(pos[v]+1)%n])
                    idx_u = i
                    idx_v = pos[v]
                    
                    # We look for a swap that replaces (u, next_u) and (v, next_v)
                    # with (u, v) and (next_u, next_v)
                    # This is valid if v is not next_u or prev_u
                    next_u_idx = (idx_u + 1) % n
                    next_v_idx = (idx_v + 1) % n
                    
                    if idx_v == idx_u or idx_v == next_u_idx or next_v_idx == idx_u:
                        continue

                    # Current edges: (u, next_u) and (v, next_v)
                    # New edges: (u, v) and (next_u, next_v)
                    next_u = tour[next_u_idx]
                    next_v = tour[next_v_idx]
                    
                    d_curr = dist_matrix[u, next_u] + dist_matrix[v, next_v]
                    d_new = dist_matrix[u, v] + dist_matrix[next_u, next_v]
                    
                    if d_new < d_curr - 1e-9:
                        # Perform 2-opt swap
                        # Reverse segment between next_u and v
                        if next_u_idx < idx_v:
                            tour[next_u_idx:idx_v+1] = reversed(tour[next_u_idx:idx_v+1])
                        else:
                            # Wrap around case
                            part = tour[next_u_idx:] + tour[:idx_v+1]
                            part.reverse()
                            split = n - next_u_idx
                            tour[next_u_idx:] = part[:split]
                            tour[:idx_v+1] = part[split:]
                        
                        # Update positions
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        dlb[u] = dlb[next_u] = dlb[v] = dlb[next_v] = False
                        improved = True
                        improved_u = True
                
                if not improved_u:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        # 4-opt move that is not reducible to 2-opt
        size = len(tour)
        p = size // 4
        a, b, c = sorted(random.sample(range(1, size - 1), 3))
        # Segments: [0..a-1], [a..b-1], [b..c-1], [c..n-1]
        new_tour = tour[:a] + tour[c:] + tour[b:c] + tour[a:b]
        return new_tour

    # Main ILS Loop
    best_tour = nearest_neighbor()
    dlb = [False] * n
    best_tour = two_opt(best_tour, dlb)
    best_length = get_tour_length(best_tour)

    current_tour = list(best_tour)
    
    # Time management
    while time.time() - start_time < time_limit - 0.05:
        # Perturb
        kicked_tour = double_bridge_kick(current_tour)
        # Local Search
        dlb = [False] * n
        new_tour = two_opt(kicked_tour, dlb)
        new_length = get_tour_length(new_tour)
        
        # Acceptance Criterion (Simple Hill Climbing / Better only)
        if new_length < best_length:
            best_tour = list(new_tour)
            best_length = new_length
            current_tour = list(new_tour)
        else:
            # Occasionally accept slightly worse to escape? 
            # For 300 nodes, just restarting from best is often fine.
            current_tour = list(best_tour)

    return best_tour
