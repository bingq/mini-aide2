import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate list: 20 nearest neighbors for each node
    num_candidates = min(n - 1, 20)
    candidates = np.argsort(dist, axis=1)[:, 1:num_candidates+1]

    def get_length(tour):
        l = 0.0
        for i in range(n):
            l += dist[tour[i], tour[(i + 1) % n]]
        return l

    def local_search(tour, length):
        best_len = length
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                v_idx = (i + 1) % n
                v = tour[v_idx]
                w_idx = (v_idx + 1) % n
                w = tour[w_idx]
                
                dist_uv = dist[u, v]
                dist_vw = dist[v, w]
                dist_uw = dist[u, w]
                
                for target in candidates[u]:
                    t_idx = pos[target]
                    t_next_idx = (t_idx + 1) % n
                    t_next = tour[t_next_idx]
                    
                    if target == u or target == v or t_next == v:
                        continue
                    
                    # 2-opt swap
                    # Current edges: (u,v) and (target, t_next)
                    # New edges: (u, target) and (v, t_next)
                    delta2 = (dist[u, target] + dist[v, t_next]) - (dist_uv + dist[target, t_next])
                    if delta2 < -1e-9:
                        if i < t_idx:
                            tour[i+1:t_idx+1] = tour[i+1:t_idx+1][::-1]
                        else:
                            part = tour[i+1:] + tour[:t_idx+1]
                            part = part[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:t_idx+1] = part[split:]
                        
                        for k in range(n): pos[tour[k]] = k
                        best_len += delta2
                        node_improved = True
                        dlb[u] = dlb[v] = dlb[target] = dlb[t_next] = False
                        break
                    
                    # Node re-insertion (2.5-opt)
                    # Remove v from (u,v,w) and insert between (target, t_next)
                    delta_ins = (dist_uw + dist[target, v] + dist[v, t_next]) - (dist_uv + dist_vw + dist[target, t_next])
                    if delta_ins < -1e-9:
                        node_v = tour.pop(v_idx)
                        new_t_idx = pos[target]
                        ins_idx = (new_t_idx + 1) % n if new_t_idx < v_idx else new_t_idx
                        tour.insert(ins_idx, node_v)
                        
                        for k in range(n): pos[tour[k]] = k
                        best_len += delta_ins
                        node_improved = True
                        dlb[u] = dlb[v] = dlb[w] = dlb[target] = dlb[t_next] = False
                        break

                if node_improved:
                    improved = True
                else:
                    dlb[u] = True
                    
                if time.time() - start_time > time_limit - 0.05:
                    return tour, best_len
        return tour, best_len

    def double_bridge_kick(tour):
        idx = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = idx[0], idx[1], idx[2]
        return tour[:i] + tour[k:] + tour[j:k] + tour[i:j]

    # Initial tour: Nearest Neighbor
    current_tour = [0]
    unvisited = set(range(1, n))
    while unvisited:
        curr = current_tour[-1]
        best_d = 2.0
        nxt = -1
        for cand in unvisited:
            d = dist[curr, cand]
            if d < best_d:
                best_d = d
                nxt = cand
        current_tour.append(nxt)
        unvisited.remove(nxt)
    
    current_len = get_length(current_tour)
    current_tour, current_len = local_search(current_tour, current_len)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search
    while time.time() - start_time < time_limit - 0.1:
        new_tour = double_bridge_kick(current_tour)
        new_len = get_length(new_tour)
        new_tour, new_len = local_search(new_tour, new_len)
        
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_len = current_len
                best_tour = list(current_tour)
        elif np.random.random() < 0.1: # Diversification
            current_tour = new_tour
            current_len = new_len

    return best_tour
