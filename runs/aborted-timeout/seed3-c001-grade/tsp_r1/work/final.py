import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_mat = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate lists (top K nearest neighbors)
    K = min(n - 1, 20)
    candidates = np.argsort(dist_mat, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        d = dist_mat[tour[:-1], tour[1:]].sum()
        d += dist_mat[tour[-1], tour[0]]
        return d

    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        curr = 0
        while unvisited:
            best_d = float('inf')
            best_node = -1
            for node in unvisited:
                d = dist_mat[curr, node]
                if d < best_d:
                    best_d = d
                    best_node = node
            curr = best_node
            unvisited.remove(curr)
            tour.append(curr)
        return tour

    def local_search(tour):
        dlb = [False] * n
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i

        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                # Try 2-opt moves with candidates
                node_improved = False
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dist_mat[u, v]

                for w in candidates[u]:
                    j = pos[w]
                    # 2-opt: (u, v) and (w, x) -> (u, w) and (v, x)
                    x_idx = (j + 1) % n
                    x = tour[x_idx]
                    if w == v or x == u:
                        continue
                    
                    if dist_mat[u, w] + dist_mat[v, x] < dist_uv + dist_mat[w, x]:
                        # Reverse segment between v and w
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            # Wrap around case
                            part = (tour[i+1:] + tour[:j+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                        
                        for node in (u, v, w, x): dlb[node] = False
                        for k, node in enumerate(tour): pos[node] = k
                        node_improved = True
                        improved = True
                        break
                
                if node_improved: continue

                # Try Node Re-insertion (2.5-opt)
                prev_u = tour[(i - 1) % n]
                removal_gain = dist_mat[prev_u, v] - (dist_mat[prev_u, u] + dist_mat[u, v])
                for w in candidates[u]:
                    j = pos[w]
                    x = tour[(j + 1) % n]
                    if w == u or x == u or w == prev_u:
                        continue
                    if removal_gain + dist_mat[w, u] + dist_mat[u, x] - dist_mat[w, x] < -1e-9:
                        node = tour.pop(i)
                        new_pos_w = pos[w]
                        tour.insert((new_pos_w + 1) % n if new_pos_w < i else new_pos_w, node)
                        for node_affected in (u, v, prev_u, w, x): dlb[node_affected] = False
                        for k, node in enumerate(tour): pos[node] = k
                        node_improved = True
                        improved = True
                        break
                
                if not node_improved:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        if n < 8: return tour[::-1]
        pos = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = pos
        return tour[:a+1] + tour[d+1:] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1]

    best_tour = nearest_neighbor()
    best_tour = local_search(best_tour)
    best_len = get_tour_length(best_tour)
    
    while time.time() - start_time < time_limit * 0.9:
        curr_tour = double_bridge_kick(best_tour[:])
        curr_tour = local_search(curr_tour)
        curr_len = get_tour_length(curr_tour)
        
        if curr_len < best_len:
            best_tour = curr_tour
            best_len = curr_len
        elif np.random.random() < 0.02:
            best_tour = curr_tour
            best_len = curr_len
            
    return best_tour
