import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))
    if n == 3:
        return [0, 1, 2]

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))

    # Precompute nearest neighbors for pruning
    num_neighbors = min(n - 1, 40)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:num_neighbors+1]

    def get_tour_length(t):
        length = 0.0
        for i in range(n):
            length += dist_matrix[t[i], t[(i + 1) % n]]
        return length

    def fast_2opt(tour, pos, current_len, deadline):
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                if time.time() > deadline:
                    return tour, current_len
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                found_improvement = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Reverse segment between u_next and v
                        a, b = i + 1, v_idx
                        if a < b:
                            tour[a:b+1] = tour[a:b+1][::-1]
                            for k in range(a, b + 1):
                                pos[tour[k]] = k
                        else:
                            part = (tour[a:] + tour[:b+1])[::-1]
                            split = n - a
                            tour[a:] = part[:split]
                            tour[:b+1] = part[split:]
                            for k in range(a, n): pos[tour[k]] = k
                            for k in range(0, b + 1): pos[tour[k]] = k
                            
                        current_len += delta
                        improved = True
                        found_improvement = True
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        u_next = tour[(i + 1) % n]
                        dist_u_unext = dist_matrix[u, u_next]
                        break
                
                if not found_improvement:
                    dlb[u] = True
                    
        return tour, current_len

    def double_bridge(tour):
        # 4-opt move to perturb the tour
        p = sorted(random.sample(range(n), 4))
        a, b, c, d = p[0], p[1], p[2], p[3]
        return tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]

    # Initial tour: Nearest Neighbor
    best_tour = [0]
    unvisited = list(range(1, n))
    curr = 0
    while unvisited:
        dists = dist_matrix[curr, unvisited]
        idx = np.argmin(dists)
        curr = unvisited.pop(idx)
        best_tour.append(curr)
    
    pos = [0] * n
    for idx, node in enumerate(best_tour):
        pos[node] = idx
    best_len = get_tour_length(best_tour)
    
    # Initial optimization
    best_tour, best_len = fast_2opt(best_tour, pos, best_len, start_time + time_limit * 0.5)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.92:
        curr_tour = double_bridge(best_tour)
        curr_pos = [0] * n
        for idx, node in enumerate(curr_tour):
            curr_pos[node] = idx
        curr_len = get_tour_length(curr_tour)
        
        curr_tour, curr_len = fast_2opt(curr_tour, curr_pos, curr_len, start_time + time_limit * 0.98)
        
        if curr_len < best_len:
            best_len = curr_len
            best_tour = curr_tour

    return best_tour
