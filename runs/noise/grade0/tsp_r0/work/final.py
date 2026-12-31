import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_mat = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))
    
    # Precompute neighbor list (top 30 nearest for each node)
    # Reducing k from 40 to 30 to allow more ILS iterations
    k_neighbors = min(n - 1, 30)
    neighbors = np.argsort(dist_mat, axis=1)[:, 1:k_neighbors+1]

    def get_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_mat[tour[i], tour[(i + 1) % n]]
        return length

    def fast_two_opt(tour, pos, current_len):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > time_limit - 0.05:
                    return tour, current_len
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist_mat[u, u_next]
                
                found_improvement_for_u = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u or v == u_next or v_next == u:
                        continue
                    
                    # Identify indices for 2-opt swap
                    idx_a, idx_b = i, v_idx
                    if idx_a > idx_b:
                        idx_a, idx_b = idx_b, idx_a
                    
                    # Edges: (tour[idx_a], tour[idx_a+1]) and (tour[idx_b], tour[idx_b+1])
                    # New: (tour[idx_a], tour[idx_b]) and (tour[idx_a+1], tour[idx_b+1])
                    idx_b_next = (idx_b + 1) % n
                    d_a_anext = d_u_unext if idx_a == i else dist_mat[tour[idx_a], tour[idx_a+1]]
                    d_b_bnext = dist_mat[tour[idx_b], tour[idx_b_next]]
                    d_a_b = dist_mat[tour[idx_a], tour[idx_b]]
                    d_anext_bnext = dist_mat[tour[idx_a+1], tour[idx_b_next]]
                    
                    delta = (d_a_b + d_anext_bnext) - (d_a_anext + d_b_bnext)
                    
                    if delta < -1e-7:
                        # Reverse segment tour[idx_a+1 : idx_b+1]
                        tour[idx_a+1 : idx_b+1] = tour[idx_a+1 : idx_b+1][::-1]
                        
                        # Update positions for the reversed segment
                        for k in range(idx_a + 1, idx_b + 1):
                            pos[tour[k]] = k
                        
                        current_len += delta
                        improved = True
                        found_improvement_for_u = True
                        # Reset DLB for the four affected nodes
                        dlb[tour[idx_a]] = dlb[tour[idx_a+1]] = dlb[tour[idx_b]] = dlb[tour[idx_b_next]] = False
                        break
                
                if not found_improvement_for_u:
                    dlb[u] = True
        return tour, current_len

    def double_bridge(tour):
        # Standard 4-opt perturbation: A-B-C-D -> A-D-C-B
        p = sorted(random.sample(range(1, n), 3))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    # Initial Tour: Nearest Neighbor
    best_tour = [0]
    unvisited = [True] * n
    unvisited[0] = False
    curr = 0
    for _ in range(n - 1):
        next_node = -1
        min_d = 1e18
        # Using precomputed dist_mat for speed
        row = dist_mat[curr]
        for j in range(n):
            if unvisited[j] and row[j] < min_d:
                min_d = row[j]
                next_node = j
        best_tour.append(next_node)
        unvisited[next_node] = False
        curr = next_node
    
    pos = [0] * n
    for i, node in enumerate(best_tour):
        pos[node] = i
    best_len = get_length(best_tour)
    best_tour, best_len = fast_two_opt(best_tour, pos, best_len)
    
    # Iterated Local Search
    while time.time() - start_time < time_limit - 0.08:
        new_tour = double_bridge(best_tour)
        new_pos = [0] * n
        for i, node in enumerate(new_tour):
            new_pos[node] = i
        new_len = get_length(new_tour)
        new_tour, new_len = fast_two_opt(new_tour, new_pos, new_len)
        
        if new_len < best_len:
            best_tour = new_tour
            best_len = new_len
            pos = new_pos
            
    return best_tour
