import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute Euclidean distance matrix
    dist_matrix = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))
    
    # Precompute candidate list: 20 nearest neighbors for each node
    num_candidates = min(n - 1, 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:num_candidates+1].tolist()

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i-1], tour[i]]
        return length

    def nearest_neighbor_tour():
        unvisited = set(range(1, n))
        tour = [0]
        curr = 0
        while unvisited:
            # Find nearest unvisited
            best_d = float('inf')
            next_node = -1
            for node in unvisited:
                d = dist_matrix[curr, node]
                if d < best_d:
                    best_d = d
                    next_node = node
            curr = next_node
            unvisited.remove(curr)
            tour.append(curr)
        return tour

    def local_search_2opt(tour, pos):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                found_for_u = False
                for v in candidates[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # 2-opt gain calculation
                    if dist_u_unext + dist_matrix[v, v_next] > dist_matrix[u, v] + dist_matrix[u_next, v_next] + 1e-9:
                        # Standardize indices for reversal: tour[i+1 : v_idx+1]
                        a, b = i + 1, v_idx
                        if a < b:
                            tour[a:b+1] = tour[a:b+1][::-1]
                        else:
                            # Wrap-around case
                            part = (tour[a:] + tour[:b+1])[::-1]
                            split = n - a
                            tour[a:] = part[:split]
                            tour[:b+1] = part[split:]
                        
                        # Update positions for the reversed segment
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = True
                        found_for_u = True
                        u_next = tour[u_next_idx]
                        dist_u_unext = dist_matrix[u, u_next]
                
                if not found_for_u:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        # 4-opt move: slice tour into 4 parts and rearrange
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial Solution
    current_tour = nearest_neighbor_tour()
    pos = [0] * n
    for i, node in enumerate(current_tour):
        pos[node] = i
        
    current_tour = local_search_2opt(current_tour, pos)
    current_len = get_tour_length(current_tour)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search Loop
    while time.time() - start_time < time_limit - 0.05:
        # Perturbation
        kicked_tour = double_bridge_kick(current_tour)
        kicked_pos = [0] * n
        for i, node in enumerate(kicked_tour):
            kicked_pos[node] = i
            
        # Local Search
        new_tour = local_search_2opt(kicked_tour, kicked_pos)
        new_len = get_tour_length(new_tour)
        
        # Acceptance Criterion
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if new_len < best_len:
                best_tour = list(new_tour)
                best_len = new_len
        elif random.random() < 0.02: # Small probability to accept worse moves
            current_tour = new_tour
            current_len = new_len

    return best_tour
