import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))

    # Precompute candidate lists (nearest neighbors)
    K = min(n - 1, 25)
    candidate_list = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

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
            # Faster min search
            dists = dist_matrix[current]
            next_node = -1
            min_d = float('inf')
            for node in unvisited:
                if dists[node] < min_d:
                    min_d = dists[node]
                    next_node = node
            unvisited.remove(next_node)
            tour.append(next_node)
            current = next_node
        return tour

    def local_search_2opt(tour, pos, dl_bits):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dl_bits[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                found_improvement = False
                for v in candidate_list[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # 2-opt swap: (u, u_next) and (v, v_next) -> (u, v) and (u_next, v_next)
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Perform swap
                        if i < v_idx:
                            a, b = i + 1, v_idx
                        else:
                            a, b = v_idx + 1, i
                        
                        # Reverse segment tour[a:b+1]
                        tour[a:b+1] = tour[a:b+1][::-1]
                        # Update positions
                        for k in range(a, b + 1):
                            pos[tour[k]] = k
                        
                        dl_bits[u] = dl_bits[u_next] = dl_bits[v] = dl_bits[v_next] = False
                        improved = True
                        found_improvement = True
                        break
                
                if not found_improvement:
                    dl_bits[u] = True
        return tour

    def double_bridge_perturb(tour):
        # 4-opt move that is not 2-opt reducible
        pos = sorted(random.sample(range(n), 4))
        a, b, c, d = pos
        # segments: [0:a], [a:b], [b:c], [c:d], [d:n]
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    current_tour = nearest_neighbor_tour()
    pos = [0] * n
    for i, node in enumerate(current_tour):
        pos[node] = i
    
    dl_bits = [False] * n
    current_tour = local_search_2opt(current_tour, pos, dl_bits)
    current_len = get_tour_length(current_tour)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search
    while time.time() - start_time < time_limit - 0.04:
        new_tour = double_bridge_perturb(current_tour)
        new_pos = [0] * n
        for i, node in enumerate(new_tour):
            new_pos[node] = i
        
        dl_bits = [False] * n
        new_tour = local_search_2opt(new_tour, new_pos, dl_bits)
        new_len = get_tour_length(new_tour)
        
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_len = current_len
                best_tour = list(current_tour)
        elif random.random() < 0.02: # Acceptance probability to escape local optima
            current_tour = new_tour
            current_len = new_len

    return best_tour
