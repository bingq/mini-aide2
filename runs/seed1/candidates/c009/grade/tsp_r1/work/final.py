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

    # Precompute neighbor lists (top K nearest neighbors)
    K = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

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
        improved = True
        pos = {node: i for i, node in enumerate(tour)}
        
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist_matrix[u, u_next]
                
                node_improved = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # Current edges: (u, u_next) and (v, v_next)
                    # New edges: (u, v) and (u_next, v_next)
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - (d_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Perform 2-opt swap
                        if i < v_idx:
                            tour[i+1:v_idx+1] = reversed(tour[i+1:v_idx+1])
                        else:
                            # Wrap around case
                            part = tour[i+1:] + tour[:v_idx+1]
                            part.reverse()
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:v_idx+1] = part[split:]
                        
                        # Update positions
                        for idx in range(n):
                            pos[tour[idx]] = idx
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        node_improved = True
                        improved = True
                        # Refresh u_next after swap
                        u_next = tour[(i + 1) % n]
                        d_u_unext = dist_matrix[u, u_next]

                if not node_improved:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        a, b, c, d = sorted(random.sample(range(n), 4))
        return tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]

    # Initial solution
    current_tour = nearest_neighbor()
    dlb = [False] * n
    current_tour = two_opt(current_tour, dlb)
    current_len = get_tour_length(current_tour)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search
    iteration = 0
    while time.time() - start_time < time_limit - 0.05:
        # Perturbation
        new_tour = double_bridge_kick(current_tour)
        
        # Local Search
        dlb = [False] * n
        new_tour = two_opt(new_tour, dlb)
        new_len = get_tour_length(new_tour)
        
        # Acceptance Criterion (Better)
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_tour = list(current_tour)
                best_len = current_len
        elif random.random() < 0.01: # Small probability to accept worse to escape
            current_tour = new_tour
            current_len = new_len
            
        iteration += 1

    return best_tour
