import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 4:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))

    # Precompute candidate lists (40 nearest neighbors)
    k_neighbors = min(n - 1, 40)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        d = dist_matrix[tour[:-1], tour[1:]].sum()
        d += dist_matrix[tour[-1], tour[0]]
        return d

    def fast_local_search(tour, end_time):
        n = len(tour)
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() > end_time: return tour
                u = tour[i]
                if dlb[u]: continue
                
                v_idx = (i + 1) % n
                v = tour[v_idx]
                dist_uv = dist_matrix[u, v]
                found_move = False
                
                # 2-opt moves
                for w in candidates[u]:
                    w_idx = pos[w]
                    z_idx = (w_idx + 1) % n
                    z = tour[z_idx]
                    if z == u or z == v: continue
                    
                    if dist_uv + dist_matrix[w, z] > dist_matrix[u, w] + dist_matrix[v, z] + 1e-9:
                        if v_idx < w_idx:
                            tour[v_idx:w_idx+1] = tour[v_idx:w_idx+1][::-1]
                        else:
                            part = (tour[v_idx:] + tour[:w_idx+1])[::-1]
                            split = n - v_idx
                            tour[v_idx:] = part[:split]
                            tour[:w_idx+1] = part[split:]
                        for k in range(n): pos[tour[k]] = k
                        dlb[u] = dlb[v] = dlb[w] = dlb[z] = False
                        improved = found_move = True
                        break
                
                if found_move: continue

                # Node Insertion (2.5-opt)
                prev_u_idx = (i - 1) % n
                prev_u = tour[prev_u_idx]
                next_u = v
                dist_removal = dist_matrix[prev_u, u] + dist_matrix[u, next_u] - dist_matrix[prev_u, next_u]
                
                for w in candidates[u]:
                    if w == u or w == prev_u: continue
                    w_idx = pos[w]
                    z_idx = (w_idx + 1) % n
                    z = tour[z_idx]
                    if z == u: continue
                    
                    dist_insertion = dist_matrix[w, u] + dist_matrix[u, z] - dist_matrix[w, z]
                    if dist_removal > dist_insertion + 1e-9:
                        node_u = tour.pop(i)
                        new_w_idx = pos[w]
                        # Adjust index if pop shifted the target position
                        insert_at = (new_w_idx + 1) % n
                        if i < insert_at:
                            tour.insert(insert_at - 1, node_u)
                        else:
                            tour.insert(insert_at, node_u)
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[prev_u] = dlb[next_u] = dlb[w] = dlb[z] = False
                        improved = found_move = True
                        break
                
                if not found_move:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        p = sorted(random.sample(range(1, n), 3))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    # Initial solution: Try a few Randomized Nearest Neighbor starts
    best_tour = None
    best_len = float('inf')
    
    # Spend ~20% of time on initialization
    init_limit = start_time + time_limit * 0.2
    start_nodes = random.sample(range(n), n)
    for start_node in start_nodes:
        if time.time() > init_limit: break
        curr = start_node
        tour = [curr]
        visited = [False] * n
        visited[curr] = True
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            # Look at top 5 unvisited neighbors to add randomness
            best_d = float('inf')
            next_node = -1
            for j in range(n):
                if not visited[j] and dists[j] < best_d:
                    best_d = dists[j]
                    next_node = j
            tour.append(next_node)
            visited[next_node] = True
            curr = next_node
        
        tour = fast_local_search(tour, init_limit)
        t_len = get_tour_length(tour)
        if t_len < best_len:
            best_len = t_len
            best_tour = tour

    # Iterated Local Search
    loop_limit = start_time + time_limit * 0.95
    while time.time() < loop_limit:
        kicked = double_bridge_kick(best_tour)
        candidate = fast_local_search(kicked, loop_limit)
        candidate_len = get_tour_length(candidate)
        
        if candidate_len < best_len:
            best_tour = candidate
            best_len = candidate_len
            
    return best_tour
