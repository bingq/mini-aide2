import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.perf_counter()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate lists (nearest neighbors)
    k_neighbors = min(n - 1, 40)
    candidate_lists = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        return dist_matrix[tour[:-1], tour[1:]].sum() + dist_matrix[tour[-1], tour[0]]

    def get_nn_tour(start_node):
        tour = np.zeros(n, dtype=int)
        tour[0] = start_node
        unvisited = np.ones(n, dtype=bool)
        unvisited[start_node] = False
        curr = start_node
        for i in range(1, n):
            dists = dist_matrix[curr]
            best_d = 1e18
            next_node = -1
            for j in range(n):
                if unvisited[j] and dists[j] < best_d:
                    best_d = dists[j]
                    next_node = j
            tour[i] = next_node
            unvisited[next_node] = False
            curr = next_node
        return tour

    def local_search(tour, limit_time):
        best_tour = tour.copy()
        pos = np.zeros(n, dtype=int)
        for i in range(n):
            pos[best_tour[i]] = i
        
        dlb = np.zeros(n, dtype=bool)
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.perf_counter() > limit_time:
                    return best_tour
                u = best_tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_prev_idx = (i - 1) % n
                v = best_tour[u_next_idx]
                p = best_tour[u_prev_idx]
                dist_uv = dist_matrix[u, v]
                dist_pu = dist_matrix[p, u]
                dist_pv = dist_matrix[p, v]
                
                improved_u = False
                for w in candidate_lists[u]:
                    idx_w = pos[w]
                    idx_w_next = (idx_w + 1) % n
                    y = best_tour[idx_w_next]
                    
                    if w == p or w == v or y == u:
                        continue

                    # 2-opt swap check
                    dist_wy = dist_matrix[w, y]
                    if dist_matrix[u, w] + dist_matrix[v, y] < dist_uv + dist_wy:
                        idx_a, idx_b = u_next_idx, idx_w
                        if idx_a <= idx_b:
                            best_tour[idx_a:idx_b+1] = best_tour[idx_a:idx_b+1][::-1]
                        else:
                            rev_len = n - idx_a + idx_b + 1
                            indices = [(idx_a + k) % n for k in range(rev_len)]
                            vals = best_tour[indices][::-1]
                            for k in range(rev_len):
                                best_tour[indices[k]] = vals[k]
                        
                        for k in range(n): pos[best_tour[k]] = k
                        dlb[u] = dlb[v] = dlb[w] = dlb[y] = False
                        improved = improved_u = True
                        break
                    
                    # 2.5-opt (Node Insertion) check: move u between w and y
                    if dist_pv + dist_matrix[w, u] + dist_matrix[u, y] < dist_pu + dist_uv + dist_wy:
                        if i < idx_w:
                            best_tour[i:idx_w] = best_tour[i+1:idx_w+1]
                            best_tour[idx_w] = u
                        else:
                            best_tour[idx_w+2:i+1] = best_tour[idx_w+1:i]
                            best_tour[idx_w+1] = u
                        
                        for k in range(n): pos[best_tour[k]] = k
                        dlb[u] = dlb[p] = dlb[v] = dlb[w] = dlb[y] = False
                        improved = improved_u = True
                        break
                
                if not improved_u:
                    dlb[u] = True
        return best_tour

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        return np.concatenate((tour[:p[0]], tour[p[2]:], tour[p[1]:p[2]], tour[p[0]:p[1]]))

    # Initial solution: try a few NN starts
    best_tour = None
    best_len = 1e18
    # Use a small number of starts to save time for ILS
    for start_node in np.linspace(0, n-1, 3, dtype=int):
        tour = get_nn_tour(start_node)
        tour = local_search(tour, start_time + 0.2)
        t_len = get_tour_length(tour)
        if t_len < best_len:
            best_len = t_len
            best_tour = tour

    # Iterated Local Search
    while time.perf_counter() - start_time < time_limit * 0.9:
        kicked = double_bridge_kick(best_tour)
        refined = local_search(kicked, start_time + time_limit * 0.95)
        refined_len = get_tour_length(refined)
        if refined_len < best_len:
            best_len = refined_len
            best_tour = refined

    return best_tour.tolist()
