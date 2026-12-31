import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))

    # Precompute candidate lists (nearest neighbors)
    # Using a slightly smaller candidate list to speed up 2-opt
    num_candidates = min(n - 1, 15)
    candidate_list = np.argsort(dist_matrix, axis=1)[:, 1:num_candidates + 1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor_tour():
        unvisited = set(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            next_node = min(unvisited, key=lambda x: dist_matrix[current, x])
            unvisited.remove(next_node)
            tour.append(next_node)
            current = next_node
        return tour

    def two_opt(tour, pos, dlb):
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
                
                found_improvement_for_u = False
                for v in candidate_list[u]:
                    j = pos[v]
                    if v == u_next or v == tour[(i - 1) % n]:
                        continue
                    
                    # Target edge (v, v_next)
                    v_next_idx = (j + 1) % n
                    v_next = tour[v_next_idx]
                    
                    # Current edges: (u, u_next) and (v, v_next)
                    # New edges: (u, v) and (u_next, v_next)
                    if dist_u_unext + dist_matrix[v, v_next] > dist_matrix[u, v] + dist_matrix[u_next, v_next]:
                        # Perform 2-opt swap
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            # Wrap around case
                            part = []
                            idx = (i + 1) % n
                            while idx != (j + 1) % n:
                                part.append(tour[idx])
                                idx = (idx + 1) % n
                            part.reverse()
                            idx = (i + 1) % n
                            for val in part:
                                tour[idx] = val
                                idx = (idx + 1) % n
                        
                        # Update positions
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = True
                        found_improvement_for_u = True
                        dist_u_unext = dist_matrix[u, tour[(i + 1) % n]]
                        u_next = tour[(i + 1) % n]
                
                if not found_improvement_for_u:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        size = n // 4
        if size < 1: return tour[:]
        
        a = random.randint(1, size)
        b = random.randint(a + 1, a + size)
        c = random.randint(b + 1, b + size)
        
        # 4 segments: [0..a-1], [a..b-1], [b..c-1], [c..n-1]
        # Recombine as: [0..a-1], [c..n-1], [b..c-1], [a..b-1]
        new_tour = tour[:a] + tour[c:] + tour[b:c] + tour[a:b]
        return new_tour

    # Initial solution
    current_tour = nearest_neighbor_tour()
    pos = [0] * n
    for i in range(n):
        pos[current_tour[i]] = i
    dlb = [False] * n
    
    current_tour = two_opt(current_tour, pos, dlb)
    current_len = get_tour_length(current_tour)
    
    best_tour = current_tour[:]
    best_len = current_len

    # Iterative Local Search
    iteration = 0
    while time.time() - start_time < time_limit - 0.05:
        # Perturb
        kicked_tour = double_bridge_kick(current_tour)
        
        # Local Search
        for i in range(n):
            pos[kicked_tour[i]] = i
        dlb = [False] * n
        new_tour = two_opt(kicked_tour, pos, dlb)
        new_len = get_tour_length(new_tour)
        
        # Acceptance Criterion (Simple Hill Climbing / Better only)
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if new_len < best_len:
                best_tour = new_tour[:]
                best_len = new_len
        elif random.random() < 0.01: # Small probability to accept worse to escape
            current_tour = new_tour
            current_len = new_len
            
        iteration += 1

    return best_tour
