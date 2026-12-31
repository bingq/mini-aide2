import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))
    
    # Precompute neighbor lists (top K nearest neighbors)
    K = min(n - 1, 50)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_nn_tour(start_node):
        tour = [0] * n
        tour[0] = start_node
        visited = [False] * n
        visited[start_node] = True
        curr = start_node
        for i in range(1, n):
            row = dist_matrix[curr]
            next_node = -1
            min_d = 1e18
            for j in range(n):
                if not visited[j]:
                    if row[j] < min_d:
                        min_d = row[j]
                        next_node = j
            tour[i] = next_node
            visited[next_node] = True
            curr = next_node
        return tour

    def get_len(t):
        l = 0
        for i in range(n):
            l += dist_matrix[t[i], t[(i+1)%n]]
        return l

    def local_search(tour, pos, dl_bits, start_time, limit):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dl_bits[u]:
                    continue
                
                idx_u = i
                idx_v = (i + 1) % n
                v = tour[idx_v]
                dist_uv = dist_matrix[u, v]
                
                found_improvement = False
                
                # 1. Try 2-opt moves
                for w in neighbors[u]:
                    idx_w = pos[w]
                    idx_z = (idx_w + 1) % n
                    z = tour[idx_z]
                    if w == v or z == u: continue
                    
                    if dist_matrix[u, w] + dist_matrix[v, z] < dist_uv + dist_matrix[w, z]:
                        if idx_u < idx_w:
                            tour[idx_u+1 : idx_w+1] = tour[idx_u+1 : idx_w+1][::-1]
                            for k in range(idx_u + 1, idx_w + 1): pos[tour[k]] = k
                        else:
                            part = (tour[idx_u+1:] + tour[:idx_w+1])[::-1]
                            split = n - (idx_u + 1)
                            tour[idx_u+1:], tour[:idx_w+1] = part[:split], part[split:]
                            for k in range(idx_u + 1, n): pos[tour[k]] = k
                            for k in range(idx_w + 1): pos[tour[k]] = k
                        
                        dl_bits[u] = dl_bits[v] = dl_bits[w] = dl_bits[z] = False
                        improved = found_improvement = True
                        break
                
                if found_improvement: continue

                # 2. Try Node Relocation (2.5-opt)
                # Move node 'v' to be between 'w' and 'z'
                prev_u = tour[(i - 1 + n) % n]
                dist_prev_u_v = dist_matrix[prev_u, u]
                dist_v_next_v = dist_matrix[u, v]
                dist_prev_u_next_v = dist_matrix[prev_u, v]
                
                for w in neighbors[u]:
                    if w == u or w == prev_u: continue
                    idx_w = pos[w]
                    idx_z = (idx_w + 1) % n
                    z = tour[idx_z]
                    if z == u: continue
                    
                    # Cost of removing u: -dist(prev_u, u) - dist(u, v) + dist(prev_u, v)
                    # Cost of inserting u: +dist(w, u) + dist(u, z) - dist(w, z)
                    gain = (dist_prev_u_next_v + dist_matrix[w, u] + dist_matrix[u, z]) - \
                           (dist_prev_u_v + dist_v_next_v + dist_matrix[w, z])
                    
                    if gain < -1e-9:
                        node_to_move = tour.pop(i)
                        new_idx_w = pos[w] # Re-fetch because pop might shift indices
                        # If we popped before the insertion point, the insertion index shifts
                        insert_idx = (new_idx_w + 1) % len(tour)
                        if insert_idx == 0 and new_idx_w == len(tour) - 1:
                            tour.append(node_to_move)
                        else:
                            tour.insert(insert_idx, node_to_move)
                        
                        for k in range(n): pos[tour[k]] = k
                        dl_bits[prev_u] = dl_bits[u] = dl_bits[v] = dl_bits[w] = dl_bits[z] = False
                        improved = found_improvement = True
                        break

                if not found_improvement:
                    dl_bits[u] = True
                if time.time() - start_time > limit:
                    return tour
        return tour

    def double_bridge_kick(tour):
        n_t = len(tour)
        cuts = sorted(np.random.choice(range(n_t), 4, replace=False))
        a, b, c, d = cuts
        new_tour = tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]
        affected = [tour[a-1], tour[a], tour[b-1], tour[b], tour[c-1], tour[c], tour[d-1], tour[d%n_t]]
        return new_tour, affected

    best_tour, best_len = None, 1e18
    for start_node in range(min(n, 8)):
        t = get_nn_tour(start_node)
        l = get_len(t)
        if l < best_len:
            best_len, best_tour = l, t

    pos = [0] * n
    for i, node in enumerate(best_tour): pos[node] = i
    dl_bits = [False] * n
    best_tour = local_search(best_tour, pos, dl_bits, start_time, time_limit - 0.1)
    best_len = get_len(best_tour)

    while time.time() - start_time < time_limit - 0.05:
        current_tour, affected_nodes = double_bridge_kick(best_tour)
        c_pos = [0] * n
        for i, node in enumerate(current_tour): c_pos[node] = i
        c_dl_bits = [True] * n
        for node in affected_nodes: c_dl_bits[node] = False
        
        current_tour = local_search(current_tour, c_pos, c_dl_bits, start_time, time_limit - 0.05)
        current_len = get_len(current_tour)
        if current_len < best_len:
            best_tour, best_len = current_tour, current_len
            
    return best_tour
