import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 4:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1))
    
    # Precompute nearest neighbors for pruning (top 40)
    k_neighbors = min(n - 1, 40)
    neighbors = np.argsort(dists, axis=1)[:, 1:k_neighbors+1]

    def get_nn_tour(start_node):
        tour = [start_node]
        unvisited = list(range(n))
        unvisited.remove(start_node)
        curr = start_node
        while unvisited:
            d_row = dists[curr, unvisited]
            idx = np.argmin(d_row)
            curr = unvisited.pop(idx)
            tour.append(curr)
        return tour

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dists[tour[i], tour[(i + 1) % n]]
        return length

    def local_search(tour, current_len, cutoff, pos):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            if time.time() > cutoff: break
            
            for i in range(n):
                a = tour[i]
                if dlb[a]: continue
                
                b_idx = (i + 1) % n
                b = tour[b_idx]
                dist_ab = dists[a, b]
                
                node_improved = False
                # 2-opt
                for c in neighbors[a]:
                    j = pos[c]
                    if c == a or c == b: continue
                    d_idx = (j + 1) % n
                    d = tour[d_idx]
                    
                    delta = (dists[a, c] + dists[b, d]) - (dist_ab + dists[c, d])
                    if delta < -1e-7:
                        # Reverse the segment between b (i+1) and c (j)
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                            for k in range(i+1, j+1): pos[tour[k]] = k
                        else:
                            # Wrap-around reversal: reverse from i+1 to end and start to j
                            part = (tour[i+1:] + tour[:j+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                            for k in range(i+1, n): pos[tour[k]] = k
                            for k in range(0, j+1): pos[tour[k]] = k
                        
                        current_len += delta
                        node_improved = improved = True
                        dlb[a] = dlb[b] = dlb[c] = dlb[d] = False
                        break
                
                if node_improved: continue

                # 2.5-opt (Node Relocation)
                prev_u = tour[(i - 1) % n]
                next_u = b
                dist_u_old = dists[prev_u, a] + dists[a, next_u]
                for v in neighbors[a]:
                    v_idx = pos[v]
                    next_v_idx = (v_idx + 1) % n
                    next_v = tour[next_v_idx]
                    if v == a or v == prev_u or next_v == a: continue
                    
                    new_dist = dists[prev_u, next_u] + dists[v, a] + dists[a, next_v]
                    if new_dist < dist_u_old + dists[v, next_v] - 1e-7:
                        node = tour.pop(i)
                        new_v_idx = pos[v]
                        insert_pos = (new_v_idx + 1) % n
                        if i < insert_pos:
                            tour.insert(insert_pos - 1, node)
                        else:
                            tour.insert(insert_pos, node)
                        
                        # Incremental pos update
                        low, high = min(i, insert_pos), max(i, insert_pos)
                        for k in range(low, high + 1):
                            if k < n: pos[tour[k]] = k
                        
                        current_len += (new_dist - (dist_u_old + dists[v, next_v]))
                        node_improved = improved = True
                        dlb[prev_u] = dlb[next_u] = dlb[v] = dlb[next_v] = False
                        break
                
                if not node_improved:
                    dlb[a] = True
                    
        return tour, current_len

    def double_bridge_kick(tour):
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx[0], idx[1], idx[2], idx[3]
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Multi-start NN to find a strong seed
    best_tour = None
    best_len = float('inf')
    seeds = [0, n // 4, n // 2, 3 * n // 4] if n > 10 else [0]
    for start_node in seeds:
        t = get_nn_tour(start_node)
        l = get_tour_length(t)
        if l < best_len:
            best_tour, best_len = t, l

    pos = [0] * n
    for i, node in enumerate(best_tour): pos[node] = i
    
    cutoff = start_time + time_limit - 0.04
    best_tour, best_len = local_search(best_tour, best_len, cutoff, pos)
    
    # Iterated Local Search Loop
    while time.time() < cutoff:
        kicked_tour = double_bridge_kick(list(best_tour))
        kicked_len = get_tour_length(kicked_tour)
        kicked_pos = [0] * n
        for i, node in enumerate(kicked_tour): kicked_pos[node] = i
        
        new_tour, new_len = local_search(kicked_tour, kicked_len, cutoff, kicked_pos)
        
        if new_len < best_len:
            best_tour, best_len = new_tour, new_len
            pos = kicked_pos
            
    return [int(x) for x in best_tour]
