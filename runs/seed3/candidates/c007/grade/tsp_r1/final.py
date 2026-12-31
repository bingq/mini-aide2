import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff * diff, axis=-1))
    
    # Precompute nearest neighbors for pruning (top 25)
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(t):
        length = 0.0
        for i in range(n):
            length += dist_matrix[t[i], t[(i + 1) % n]]
        return length

    def fast_two_opt(tour, pos_in_tour, current_len, dlb):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > time_limit * 0.92:
                    return tour, current_len
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dist_matrix[u, v]
                
                found_better = False
                for neighbor_w in neighbors[u]:
                    j = pos_in_tour[neighbor_w]
                    # Potential edges to swap: (u, v) and (w, z)
                    # w is neighbor_w, z is tour[j+1]
                    w = neighbor_w
                    j_next_idx = (j + 1) % n
                    z = tour[j_next_idx]
                    
                    if w == u or w == v or z == u:
                        continue
                    
                    # 2-opt swap: (u, v), (w, z) -> (u, w), (v, z)
                    # This reverses the segment between v and w
                    delta = (dist_matrix[u, w] + dist_matrix[v, z]) - (dist_uv + dist_matrix[w, z])
                    
                    if delta < -1e-7:
                        # Reverse segment from tour[i+1] to tour[j]
                        if i < j:
                            idx_start, idx_end = i + 1, j
                            tour[idx_start:idx_end+1] = tour[idx_start:idx_end+1][::-1]
                            pos_in_tour[tour[idx_start:idx_end+1]] = np.arange(idx_start, idx_end+1)
                        else:
                            # Wrap around case
                            # Segment is [i+1, ..., n-1, 0, ..., j]
                            indices = np.concatenate([np.arange(i + 1, n), np.arange(0, j + 1)])
                            nodes = tour[indices]
                            reversed_nodes = nodes[::-1]
                            tour[indices] = reversed_nodes
                            pos_in_tour[reversed_nodes] = indices
                        
                        current_len += delta
                        dlb[u] = dlb[v] = dlb[w] = dlb[z] = False
                        found_better = True
                        improved = True
                        dist_uv = dist_matrix[u, tour[(i + 1) % n]] # Update for next neighbor check
                        v = tour[(i + 1) % n]
                
                if not found_better:
                    dlb[u] = True
        return tour, current_len

    # 1. Initial Tour: Farthest Insertion
    tour_list = [0]
    unvisited = list(range(1, n))
    dists_to_tour = dist_matrix[0].copy()
    
    while unvisited:
        farthest_idx = np.argmax(dists_to_tour[unvisited])
        p = unvisited.pop(farthest_idx)
        
        best_cost = float('inf')
        best_pos = -1
        for i in range(len(tour_list)):
            u, v = tour_list[i], tour_list[(i + 1) % len(tour_list)]
            cost = dist_matrix[u, p] + dist_matrix[p, v] - dist_matrix[u, v]
            if cost < best_cost:
                best_cost = cost
                best_pos = i + 1
        tour_list.insert(best_pos, p)
        dists_to_tour = np.minimum(dists_to_tour, dist_matrix[p])

    current_tour = np.array(tour_list)
    pos_in_tour = np.zeros(n, dtype=int)
    pos_in_tour[current_tour] = np.arange(n)
    current_len = get_tour_length(current_tour)
    dlb = np.zeros(n, dtype=bool)
    
    current_tour, current_len = fast_two_opt(current_tour, pos_in_tour, current_len, dlb)
    best_tour = current_tour.copy()
    best_len = current_len

    # 2. Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        # Double-Bridge Move
        pos = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = pos[0], pos[1], pos[2]
        new_tour = np.concatenate((current_tour[0:i], current_tour[k:n], current_tour[j:k], current_tour[i:j]))
        
        new_pos = np.zeros(n, dtype=int)
        new_pos[new_tour] = np.arange(n)
        new_len = get_tour_length(new_tour)
        
        dlb.fill(False)
        new_tour, new_len = fast_two_opt(new_tour, new_pos, new_len, dlb)
        
        if new_len < current_len:
            current_tour, current_len, pos_in_tour = new_tour, new_len, new_pos
            if current_len < best_len:
                best_len, best_tour = current_len, current_tour.copy()
        elif np.random.random() < 0.02: # Acceptance probability for diversification
            current_tour, current_len, pos_in_tour = new_tour, new_len, new_pos

    return best_tour.tolist()
