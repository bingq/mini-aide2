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
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute nearest neighbors for pruning
    K = min(40, n - 1)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = list(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            best_d = 1e18
            best_idx = -1
            # Simple search for speed
            for i, node in enumerate(unvisited):
                d = dist_matrix[current, node]
                if d < best_d:
                    best_d = d
                    best_idx = i
            current = unvisited.pop(best_idx)
            tour.append(current)
        return tour

    def apply_2opt(tour, pos, i, j):
        # Reverses the segment tour[i+1 : j+1]
        if i < j:
            tour[i+1:j+1] = tour[i+1:j+1][::-1]
            for k in range(i + 1, j + 1):
                pos[tour[k]] = k
        else:
            # Wrap-around case
            part = tour[i+1:] + tour[:j+1]
            part = part[::-1]
            split = n - (i + 1)
            tour[i+1:] = part[:split]
            tour[:j+1] = part[split:]
            for k in range(i + 1, n): pos[tour[k]] = k
            for k in range(0, j + 1): pos[tour[k]] = k

    def local_search(tour, current_len, dlb, pos):
        improved_overall = True
        while improved_overall:
            improved_overall = False
            for i in range(n):
                u = tour[i]
                if dlb[u]: continue
                
                improved_u = False
                idx_v = (i + 1) % n
                v = tour[idx_v]
                dist_uv = dist_matrix[u, v]
                
                # 2-opt moves
                for x in neighbors[u]:
                    idx_x = pos[x]
                    idx_y = (idx_x + 1) % n
                    y = tour[idx_y]
                    if x == v or y == u: continue
                    
                    delta = dist_matrix[u, x] + dist_matrix[v, y] - dist_uv - dist_matrix[x, y]
                    if delta < -1e-9:
                        apply_2opt(tour, pos, i, idx_x)
                        current_len += delta
                        dlb[u] = dlb[v] = dlb[x] = dlb[y] = False
                        v = tour[(i + 1) % n]
                        dist_uv = dist_matrix[u, v]
                        improved_u = improved_overall = True

                # Node Insertion (2.5-opt)
                if not improved_u:
                    prev_u = tour[(i - 1) % n]
                    dist_prev_u_v = dist_matrix[prev_u, v]
                    dist_prev_u_u = dist_matrix[prev_u, u]
                    for x in neighbors[u]:
                        idx_x = pos[x]
                        idx_y = (idx_x + 1) % n
                        y = tour[idx_y]
                        if x == u or y == u or x == prev_u: continue
                        
                        # Cost of removing u and inserting it between x and y
                        delta = (dist_matrix[prev_u, v] + dist_matrix[x, u] + dist_matrix[u, y] - 
                                 dist_prev_u_u - dist_uv - dist_matrix[x, y])
                        
                        if delta < -1e-9:
                            # Remove u
                            tour.pop(i)
                            if idx_x > i: idx_x -= 1
                            # Insert u after x
                            tour.insert(idx_x + 1, u)
                            # Update pos
                            for k in range(min(i, idx_x), max(i, idx_x) + 2):
                                if k < n: pos[tour[k]] = k
                            current_len += delta
                            dlb[u] = dlb[v] = dlb[x] = dlb[y] = dlb[prev_u] = False
                            improved_u = improved_overall = True
                            break

                if not improved_u:
                    dlb[u] = True
                if time.time() - start_time > time_limit * 0.95:
                    return tour, current_len
        return tour, current_len

    def double_bridge_kick(tour):
        p = sorted(random.sample(range(n), 4))
        a, b, c, d = p
        new_tour = tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]
        affected = [tour[a-1], tour[a], tour[b-1], tour[b], tour[c-1], tour[c], tour[d-1], tour[d%n]]
        return new_tour, affected

    # Initial Solution
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    pos = [0] * n
    for i, node in enumerate(current_tour): pos[node] = i
    dlb = [False] * n
    current_tour, current_len = local_search(current_tour, current_len, dlb, pos)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.85:
        kicked_tour, affected_nodes = double_bridge_kick(current_tour)
        kicked_len = get_tour_length(kicked_tour)
        for i, node in enumerate(kicked_tour): pos[node] = i
        for node in affected_nodes: dlb[node] = False
            
        new_tour, new_len = local_search(kicked_tour, kicked_len, dlb, pos)
        
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_tour = list(current_tour)
                best_len = current_len
        elif new_len < current_len * 1.005 and random.random() < 0.15:
            current_tour = new_tour
            current_len = new_len
        else:
            if random.random() < 0.05:
                current_tour = list(best_tour)
                current_len = best_len
                for i, node in enumerate(current_tour): pos[node] = i
                dlb = [False] * n

    return best_tour
