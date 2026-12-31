import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix and neighbor lists
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))
    
    # Neighbor list for pruning search space
    K = min(n - 1, 40)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_length(tour):
        L = 0.0
        for i in range(n):
            L += dist_matrix[tour[i], tour[(i + 1) % n]]
        return L

    def nearest_neighbor(start_node=0):
        tour = [start_node]
        unvisited = [True] * n
        unvisited[start_node] = False
        curr = start_node
        for _ in range(n - 1):
            best_d = 1e18
            next_node = -1
            for neighbor in neighbors[curr]:
                if unvisited[neighbor]:
                    d = dist_matrix[curr, neighbor]
                    if d < best_d:
                        best_d, next_node = d, neighbor
            if next_node == -1:
                for i in range(n):
                    if unvisited[i]:
                        d = dist_matrix[curr, i]
                        if d < best_d:
                            best_d, next_node = d, i
            tour.append(next_node)
            unvisited[next_node] = False
            curr = next_node
        return tour

    def local_search(tour, pos, end_time):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            if time.time() > end_time: break
            
            for i in range(n):
                u = tour[i]
                if dlb[u]: continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                d_uv = dist_matrix[u, v]
                
                node_improved = False
                # 2-opt moves
                for w in neighbors[u]:
                    j = pos[w]
                    x_idx = (j + 1) % n
                    x = tour[x_idx]
                    if w == v or x == u: continue
                    
                    if d_uv + dist_matrix[w, x] > dist_matrix[u, w] + dist_matrix[v, x] + 1e-9:
                        if i < j:
                            idx_a, idx_b = i + 1, j
                        else:
                            idx_a, idx_b = j + 1, i
                        
                        tour[idx_a:idx_b+1] = tour[idx_a:idx_b+1][::-1]
                        for k in range(idx_a, idx_b + 1):
                            pos[tour[k]] = k
                        
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        node_improved = improved = True
                        d_uv = dist_matrix[u, tour[(i+1)%n]]
                        v = tour[(i+1)%n]

                # Node insertion (2.5-opt)
                if not node_improved:
                    prev_u_idx = (i - 1) % n
                    prev_u = tour[prev_u_idx]
                    gain = dist_matrix[prev_u, u] + dist_matrix[u, v] - dist_matrix[prev_u, v]
                    for w in neighbors[u]:
                        v_idx = pos[w]
                        v_next_idx = (v_idx + 1) % n
                        v_next = tour[v_next_idx]
                        if w == prev_u or w == v: continue
                        
                        cost = dist_matrix[w, u] + dist_matrix[u, v_next] - dist_matrix[w, v_next]
                        if gain > cost + 1e-9:
                            node_to_move = tour.pop(i)
                            new_pos_w = pos[w]
                            insert_idx = (new_pos_w + 1) % n
                            if insert_idx == 0: tour.append(node_to_move)
                            else: tour.insert(insert_idx, node_to_move)
                            
                            for k in range(n): pos[tour[k]] = k
                            dlb[u] = dlb[prev_u] = dlb[v] = dlb[w] = dlb[v_next] = False
                            node_improved = improved = True
                            break
                
                if not node_improved:
                    dlb[u] = True
        return tour

    # Initial construction
    current_tour = nearest_neighbor(0)
    pos = [0] * n
    for idx, node in enumerate(current_tour):
        pos[node] = idx
        
    current_tour = local_search(current_tour, pos, start_time + time_limit * 0.3)
    best_tour = list(current_tour)
    best_len = get_length(best_tour)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.95:
        # Double-bridge kick
        if n < 8: break
        idx = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = idx
        kicked_tour = current_tour[:a] + current_tour[c:d] + current_tour[b:c] + current_tour[a:b] + current_tour[d:]
        for i, node in enumerate(kicked_tour):
            pos[node] = i
        
        kicked_tour = local_search(kicked_tour, pos, start_time + time_limit * 0.98)
        current_len = get_length(kicked_tour)
        
        if current_len < best_len:
            best_len = current_len
            best_tour = list(kicked_tour)
            current_tour = kicked_tour
        else:
            # Acceptance: restart from best
            current_tour = list(best_tour)
            for i, node in enumerate(current_tour):
                pos[node] = i

    return best_tour
