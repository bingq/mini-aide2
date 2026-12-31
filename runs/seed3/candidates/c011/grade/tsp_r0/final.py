import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate list (nearest neighbors)
    # Using 30 neighbors for a slightly wider search than n004
    candidates = [np.argsort(dist_matrix[i])[1:31].tolist() for i in range(n)]

    def get_tour_length(t):
        length = 0.0
        for i in range(n):
            length += dist_matrix[t[i], t[(i + 1) % n]]
        return length

    def local_search(tour, pos, current_len):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            if time.time() - start_time > time_limit - 0.06:
                break
            
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                u_prev_idx = (i - 1 + n) % n
                u_prev = tour[u_prev_idx]

                # 1. 2-opt moves
                for v in candidates[u]:
                    j = pos[v]
                    v_next_idx = (j + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u or v == u_next or v_next == u:
                        continue
                    
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_matrix[u, u_next] + dist_matrix[v, v_next])
                    
                    if delta < -1e-7:
                        # Reverse segment between u_next and v
                        if i < j:
                            tour[i+1 : j+1] = tour[i+1 : j+1][::-1]
                            for k in range(i+1, j+1): pos[tour[k]] = k
                        else:
                            part = tour[i+1:] + tour[:j+1]
                            part = part[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                            for k in range(i+1, n): pos[tour[k]] = k
                            for k in range(0, j+1): pos[tour[k]] = k

                        current_len += delta
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        node_improved = True
                        improved = True
                        u_next = tour[(i + 1) % n]
                
                # 2. Node Re-insertion (Or-opt-1)
                if not node_improved:
                    remove_cost = dist_matrix[u_prev, u_next] - (dist_matrix[u_prev, u] + dist_matrix[u, u_next])
                    for v in candidates[u]:
                        j = pos[v]
                        v_next_idx = (j + 1) % n
                        v_next = tour[v_next_idx]
                        if v == u or v == u_prev or v == u_next:
                            continue
                        
                        insert_cost = (dist_matrix[v, u] + dist_matrix[u, v_next]) - dist_matrix[v, v_next]
                        if remove_cost + insert_cost < -1e-7:
                            node = tour.pop(i)
                            if i < j:
                                tour.insert(j, node)
                            else:
                                tour.insert(j + 1, node)
                            
                            for k in range(n): pos[tour[k]] = k
                            current_len += (remove_cost + insert_cost)
                            dlb[u] = dlb[u_prev] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                            node_improved = True
                            improved = True
                            break

                if not node_improved:
                    dlb[u] = True
        return tour, pos, current_len

    def double_bridge_kick(tour):
        a, b, c = sorted(random.sample(range(1, n - 1), 3))
        return tour[0:a] + tour[c:n] + tour[b:c] + tour[a:b]

    # Initial Tour: Nearest Neighbor
    best_tour = [0]
    unvisited = set(range(1, n))
    curr = 0
    while unvisited:
        next_node = -1
        for cand in candidates[curr]:
            if cand in unvisited:
                next_node = cand
                break
        if next_node == -1:
            next_node = min(unvisited, key=lambda x: dist_matrix[curr, x])
        best_tour.append(next_node)
        unvisited.remove(next_node)
        curr = next_node
    
    pos = [0] * n
    for i, node in enumerate(best_tour):
        pos[node] = i
    best_len = get_tour_length(best_tour)
    
    # Initial Local Search
    best_tour, pos, best_len = local_search(best_tour, pos, best_len)

    # Iterated Local Search
    while time.time() - start_time < time_limit - 0.08:
        kicked_tour = double_bridge_kick(best_tour)
        k_pos = [0] * n
        for i, node in enumerate(kicked_tour):
            k_pos[node] = i
        k_len = get_tour_length(kicked_tour)
        
        new_tour, new_pos, new_len = local_search(kicked_tour, k_pos, k_len)
        
        if new_len < best_len:
            best_tour, pos, best_len = new_tour, new_pos, new_len
            
    return best_tour
