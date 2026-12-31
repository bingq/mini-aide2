import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix_sq = np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1)
    dist_matrix = np.sqrt(dist_matrix_sq)
    
    # Candidate list: 25 nearest neighbors for each node
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix_sq, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def local_search(tour, current_len, limit_time):
        best_tour = list(tour)
        best_len = current_len
        pos = [0] * n
        for i, node in enumerate(best_tour):
            pos[node] = i
            
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                u = best_tour[i]
                if dlb[u]: continue
                
                idx_u = i
                idx_v = (i + 1) % n
                v = best_tour[idx_v]
                idx_prev_u = (i - 1 + n) % n
                prev_u = best_tour[idx_prev_u]
                
                dist_uv = dist_matrix[u, v]
                dist_prevu_u = dist_matrix[prev_u, u]
                
                node_improved = False
                for w in neighbors[u]:
                    idx_w = pos[w]
                    idx_x = (idx_w + 1) % n
                    x = best_tour[idx_x]
                    
                    if w == v or x == u: continue
                    
                    # 1. 2-opt swap: (u,v), (w,x) -> (u,w), (v,x)
                    delta_2opt = (dist_matrix[u, w] + dist_matrix[v, x]) - (dist_uv + dist_matrix[w, x])
                    if delta_2opt < -1e-7:
                        if idx_v < idx_w:
                            best_tour[idx_v:idx_w+1] = best_tour[idx_v:idx_w+1][::-1]
                            for k in range(idx_v, idx_w + 1): pos[best_tour[k]] = k
                        else:
                            seg_len = (idx_w - idx_v + n) % n + 1
                            for k in range(seg_len // 2):
                                a, b = (idx_v + k) % n, (idx_w - k + n) % n
                                best_tour[a], best_tour[b] = best_tour[b], best_tour[a]
                                pos[best_tour[a]], pos[best_tour[b]] = a, b
                        
                        best_len += delta_2opt
                        improved = node_improved = True
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        v, dist_uv = best_tour[(pos[u] + 1) % n], dist_matrix[u, best_tour[(pos[u] + 1) % n]]
                        continue

                    # 2. Node Insertion: Relocate u between w and x
                    if w != prev_u:
                        delta_ins = (dist_matrix[prev_u, v] + dist_matrix[w, u] + dist_matrix[u, x]) - \
                                    (dist_prevu_u + dist_uv + dist_matrix[w, x])
                        if delta_ins < -1e-7:
                            old_idx = pos[u]
                            node_u = best_tour.pop(old_idx)
                            new_pos_w = pos[w]
                            insert_idx = (new_pos_w + 1) if old_idx > new_pos_w else new_pos_w
                            best_tour.insert(insert_idx, node_u)
                            lo, hi = min(old_idx, insert_idx), max(old_idx, insert_idx)
                            for k in range(lo, hi + 1): pos[best_tour[k]] = k
                            best_len += delta_ins
                            improved = node_improved = True
                            dlb[u] = dlb[v] = dlb[w] = dlb[x] = dlb[prev_u] = False
                            break

                if not node_improved:
                    dlb[u] = True
                if time.time() - start_time > limit_time:
                    return best_tour, best_len
        return best_tour, best_len

    def double_bridge_kick(tour):
        idx = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = idx
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Multi-start Nearest Neighbor
    best_init_tour, best_init_len = None, float('inf')
    for start_node in range(0, min(n, 50), 10):
        visited, curr = [False] * n, start_node
        tour, t_len = [curr], 0
        visited[curr] = True
        for _ in range(n - 1):
            nxt, d_min, row = -1, 1e18, dist_matrix_sq[curr]
            for j in range(n):
                if not visited[j] and row[j] < d_min:
                    d_min, nxt = row[j], j
            tour.append(nxt)
            t_len += dist_matrix[curr, nxt]
            visited[nxt], curr = True, nxt
        t_len += dist_matrix[tour[-1], tour[0]]
        if t_len < best_init_len:
            best_init_len, best_init_tour = t_len, tour

    best_tour, best_len = local_search(best_init_tour, best_init_len, time_limit * 0.7)
    
    while time.time() - start_time < time_limit * 0.9:
        kicked_tour = double_bridge_kick(best_tour)
        kicked_len = get_tour_length(kicked_tour)
        new_tour, new_len = local_search(kicked_tour, kicked_len, time_limit * 0.9)
        
        if new_len < best_len:
            best_len, best_tour = new_len, new_tour
        elif new_len < best_len * 1.003 and np.random.random() < 0.03:
            best_tour, best_len = new_tour, new_len

    return best_tour
