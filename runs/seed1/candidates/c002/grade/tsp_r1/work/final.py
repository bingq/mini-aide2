import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))
    
    # Precompute candidate neighbors (nearest 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:21]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_d = 1e18
            nxt = -1
            dists = dist_matrix[curr]
            for i in range(n):
                if not visited[i] and dists[i] < best_d:
                    best_d = dists[i]
                    nxt = i
            tour.append(nxt)
            visited[nxt] = True
        return tour

    def local_search(tour, length, pos):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            if time.time() - start_time > time_limit * 0.9:
                break
            
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist_matrix[u, u_next]
                
                # 2-opt
                for v in candidates[u]:
                    j = pos[v]
                    v_next_idx = (j + 1) % n
                    v_next = tour[v_next_idx]
                    
                    # Check 2-opt swap
                    # Case 1: edge (u, u_next) and (v, v_next)
                    if i < j:
                        delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - (d_u_unext + dist_matrix[v, v_next])
                        if delta < -1e-7:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                            for k in range(i+1, j+1): pos[tour[k]] = k
                            length += delta
                            node_improved = improved = True
                            dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                            u_next, d_u_unext = tour[u_next_idx], dist_matrix[u, tour[u_next_idx]]

                # Node relocation (1-shift)
                if not node_improved:
                    u_prev = tour[(i - 1) % n]
                    removed_cost = dist_matrix[u_prev, u] + dist_matrix[u, u_next]
                    reconnect_cost = dist_matrix[u_prev, u_next]
                    for v in candidates[u]:
                        j = pos[v]
                        if i == j or (i - 1) % n == j: continue
                        v_next = tour[(j + 1) % n]
                        delta = (dist_matrix[v, u] + dist_matrix[u, v_next]) - dist_matrix[v, v_next] + (reconnect_cost - removed_cost)
                        if delta < -1e-7:
                            node = tour.pop(i)
                            new_idx = pos[v]
                            if i < new_idx: tour.insert(new_idx, node)
                            else: tour.insert(new_idx + 1, node)
                            for k in range(min(i, new_idx), max(i, new_idx) + 1): pos[tour[k]] = k
                            length += delta
                            node_improved = improved = True
                            dlb[u] = dlb[u_prev] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                            break
                
                if not node_improved:
                    dlb[u] = True
        return tour, length

    def double_bridge(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    curr_tour = nearest_neighbor()
    curr_pos = [0] * n
    for i, node in enumerate(curr_tour): curr_pos[node] = i
    curr_len = get_tour_length(curr_tour)
    curr_tour, curr_len = local_search(curr_tour, curr_len, curr_pos)
    
    best_tour, best_len = list(curr_tour), curr_len

    while time.time() - start_time < time_limit * 0.85:
        p_tour = double_bridge(curr_tour)
        p_pos = [0] * n
        for i, node in enumerate(p_tour): p_pos[node] = i
        p_len = get_tour_length(p_tour)
        new_tour, new_len = local_search(p_tour, p_len, p_pos)
        
        if new_len < curr_len + 1e-7 or np.random.random() < 0.02:
            curr_tour, curr_len = new_tour, new_len
            if curr_len < best_len:
                best_len, best_tour = curr_len, list(curr_tour)

    return best_tour
