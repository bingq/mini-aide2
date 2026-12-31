import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))

    # Precompute candidate list (nearest neighbors)
    k_neighbors = min(n - 1, 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def farthest_insertion():
        unvisited = list(range(1, n))
        tour = [0]
        farthest_idx = int(np.argmax(dist_matrix[0]))
        tour.append(farthest_idx)
        unvisited.remove(farthest_idx)
        
        min_dists = dist_matrix[tour].min(axis=0)
        while unvisited:
            f_node = unvisited[np.argmax(min_dists[unvisited])]
            best_inc = float('inf')
            best_pos = -1
            for i in range(len(tour)):
                u, v = tour[i], tour[(i + 1) % len(tour)]
                inc = dist_matrix[u, f_node] + dist_matrix[f_node, v] - dist_matrix[u, v]
                if inc < best_inc:
                    best_inc, best_pos = inc, i + 1
            tour.insert(best_pos, f_node)
            unvisited.remove(f_node)
            min_dists = np.minimum(min_dists, dist_matrix[f_node])
        return tour

    def local_search(tour, current_len, end_t):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() > end_t:
                    return tour, current_len
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dist_matrix[u, v]
                
                node_improved = False
                # 1. 2-opt moves using candidate list
                for neighbor in candidates[u]:
                    j = pos[neighbor]
                    j_next = (j + 1) % n
                    neighbor_next = tour[j_next]
                    
                    if neighbor == v or neighbor == u or neighbor_next == u:
                        continue
                    
                    delta = (dist_matrix[u, neighbor] + dist_matrix[v, neighbor_next]) - \
                            (dist_uv + dist_matrix[neighbor, neighbor_next])
                    
                    if delta < -1e-7:
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            part = (tour[i+1:] + tour[:j+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                        
                        # Update positions efficiently
                        for k in range(n): pos[tour[k]] = k
                        current_len += delta
                        improved = node_improved = True
                        dlb[u] = dlb[v] = dlb[neighbor] = dlb[neighbor_next] = False
                        break
                
                if node_improved: continue

                # 2. Node Relocation (2.5-opt)
                u_prev = tour[(i - 1) % n]
                dist_u_edges = dist_matrix[u_prev, u] + dist_matrix[u, v]
                dist_u_gap = dist_matrix[u_prev, v]
                
                for neighbor in candidates[u]:
                    if neighbor == u or neighbor == u_prev:
                        continue
                    
                    n_idx = pos[neighbor]
                    n_next = tour[(n_idx + 1) % n]
                    
                    delta = (dist_u_gap - dist_u_edges) + \
                            (dist_matrix[neighbor, u] + dist_matrix[u, n_next] - dist_matrix[neighbor, n_next])
                    
                    if delta < -1e-7:
                        node_to_move = tour.pop(i)
                        new_pos = pos[neighbor]
                        if i < new_pos:
                            tour.insert(new_pos, node_to_move)
                        else:
                            tour.insert(new_pos + 1, node_to_move)
                        
                        for k in range(n): pos[tour[k]] = k
                        current_len += delta
                        improved = node_improved = True
                        dlb[u_prev] = dlb[u] = dlb[v] = dlb[neighbor] = dlb[n_next] = False
                        break

                if not node_improved:
                    dlb[u] = True
                    
        return tour, current_len

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = p[0], p[1], p[2]
        return tour[:i] + tour[k:] + tour[j:k] + tour[i:j]

    # Initial Solution
    current_tour = farthest_insertion()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = local_search(current_tour, current_len, start_time + time_limit * 0.3)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search
    loop_limit = start_time + time_limit * 0.96
    while time.time() < loop_limit:
        kicked_tour = double_bridge_kick(current_tour)
        kicked_len = get_tour_length(kicked_tour)
        
        new_tour, new_len = local_search(kicked_tour, kicked_len, loop_limit)
        
        # Acceptance Criterion
        if new_len < current_len + 1e-7:
            current_tour, current_len = new_tour, new_len
            if current_len < best_len - 1e-7:
                best_len, best_tour = current_len, list(current_tour)
        else:
            # Simulated Annealing-like acceptance or reset
            if np.random.random() < 0.1:
                current_tour, current_len = new_tour, new_len
            elif np.random.random() < 0.1:
                current_tour, current_len = list(best_tour), best_len

    return best_tour
