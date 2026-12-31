import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 4:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff * diff, axis=-1))

    # Precompute candidate lists (nearest neighbors)
    # k=60 is robust for n=300 within the 1s limit using don't-look bits
    k_neighbors = min(n - 1, 60)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(t):
        length = 0.0
        for i in range(n):
            length += dist_matrix[t[i], t[(i + 1) % n]]
        return length

    def get_nn_tour(start_node):
        unvisited = set(range(n))
        unvisited.remove(start_node)
        tour = [start_node]
        curr = start_node
        while unvisited:
            row = dist_matrix[curr]
            best_d = 2.0
            next_node = -1
            for node in unvisited:
                if row[node] < best_d:
                    best_d = row[node]
                    next_node = node
            tour.append(next_node)
            unvisited.remove(next_node)
            curr = next_node
        return tour

    # 1. Initial Tour: Best of a few Nearest Neighbor starts
    best_initial_tour = get_nn_tour(0)
    best_initial_len = get_tour_length(best_initial_tour)
    for i in range(1, min(n, 5)):
        tmp_tour = get_nn_tour(i)
        tmp_len = get_tour_length(tmp_tour)
        if tmp_len < best_initial_len:
            best_initial_len = tmp_len
            best_initial_tour = tmp_tour

    def fast_2opt(tour, limit_time):
        best_t = list(tour)
        pos = [0] * n
        for i, city in enumerate(best_t):
            pos[city] = i
            
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            if time.time() > limit_time:
                break
            for i in range(n):
                u = best_t[i]
                if dlb[u]: continue
                
                v_idx = (i + 1) % n
                v = best_t[v_idx]
                dist_uv = dist_matrix[u, v]
                
                node_improved = False
                for neighbor in candidates[u]:
                    j = pos[neighbor]
                    w_idx = (j + 1) % n
                    w = best_t[w_idx]
                    
                    if v == neighbor or u == w:
                        continue
                    
                    # 2-opt gain: (d(u,v) + d(neighbor,w)) - (d(u,neighbor) + d(v,w))
                    if dist_matrix[u, neighbor] + dist_matrix[v, w] < dist_uv + dist_matrix[neighbor, w] - 1e-9:
                        idx1, idx2 = i, j
                        if idx1 > idx2:
                            idx1, idx2 = idx2, idx1
                        
                        # Reverse segment best_t[idx1+1 : idx2+1]
                        best_t[idx1+1 : idx2+1] = best_t[idx1+1 : idx2+1][::-1]
                        
                        for k in range(idx1 + 1, idx2 + 1):
                            pos[best_t[k]] = k
                        
                        # Reset don't-look bits for the four affected nodes
                        dlb[u] = dlb[v] = dlb[neighbor] = dlb[w] = False
                        node_improved = True
                        improved = True
                        dist_uv = dist_matrix[u, best_t[(i+1)%n]]
                        break
                
                if not node_improved:
                    dlb[u] = True
        return best_t

    # Initial refinement
    tour = fast_2opt(best_initial_tour, start_time + time_limit * 0.25)
    best_tour = list(tour)
    best_len = get_tour_length(best_tour)

    # 2. Iterated Local Search
    while time.time() - start_time < time_limit * 0.92:
        # Double-bridge perturbation
        if n < 8: break
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = p[0], p[1], p[2]
        # Segments: [0:i], [i:j], [j:k], [k:n] -> [0:i], [j:k], [i:j], [k:n]
        new_tour = tour[0:i] + tour[j:k] + tour[i:j] + tour[k:n]
        
        # Local Search
        new_tour = fast_2opt(new_tour, start_time + time_limit * 0.97)
        new_len = get_tour_length(new_tour)
        
        if new_len < best_len - 1e-9:
            best_len = new_len
            best_tour = list(new_tour)
            tour = list(new_tour)
        elif abs(new_len - best_len) < 1e-9:
            # Accept equal length to explore plateaus
            tour = list(new_tour)
        else:
            # Acceptance criterion: occasionally accept slightly worse for exploration
            # but with 1s limit, returning to best is usually more effective.
            tour = list(best_tour)
            
    return [int(x) for x in best_tour]
