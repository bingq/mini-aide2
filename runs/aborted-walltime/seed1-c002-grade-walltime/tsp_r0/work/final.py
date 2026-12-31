import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dx = points[:, 0:1] - points[:, 0:1].T
    dy = points[:, 1:2] - points[:, 1:2].T
    dist = np.sqrt(dx*dx + dy*dy)
    
    # Precompute candidate lists (top K nearest neighbors)
    K = min(25, n - 1)
    candidates = np.argsort(dist, axis=1)[:, 1:K+1]

    def get_length(tour):
        L = 0.0
        for i in range(n):
            L += dist[tour[i], tour[(i + 1) % n]]
        return L

    def farthest_insertion():
        idx = np.unravel_index(np.argmax(dist), dist.shape)
        tour = [idx[0], idx[1]]
        unvisited = set(range(n))
        unvisited.remove(idx[0])
        unvisited.remove(idx[1])
        min_dist_to_tour = np.minimum(dist[:, idx[0]], dist[:, idx[1]])
        
        while unvisited:
            farthest_node = -1
            max_d = -1.0
            for node in unvisited:
                if min_dist_to_tour[node] > max_d:
                    max_d = min_dist_to_tour[node]
                    farthest_node = node
            
            best_insertion_cost = float('inf')
            best_idx = -1
            for i in range(len(tour)):
                u, v = tour[i], tour[(i + 1) % len(tour)]
                cost = dist[u, farthest_node] + dist[farthest_node, v] - dist[u, v]
                if cost < best_insertion_cost:
                    best_insertion_cost = cost
                    best_idx = i + 1
            
            tour.insert(best_idx, farthest_node)
            unvisited.remove(farthest_node)
            min_dist_to_tour = np.minimum(min_dist_to_tour, dist[:, farthest_node])
        return tour

    def local_search(tour, end_t):
        best_tour = list(tour)
        dlb = [False] * n
        pos = [0] * n
        for i, node in enumerate(best_tour):
            pos[node] = i
            
        improved = True
        while improved and time.time() < end_t:
            improved = False
            for i in range(n):
                u = best_tour[i]
                if dlb[u]: continue
                
                node_improved = False
                v_idx = (i + 1) % n
                v = best_tour[v_idx]
                d_uv = dist[u, v]
                
                # 2-opt moves
                for neighbor in candidates[u]:
                    j = pos[neighbor]
                    w_idx = (j + 1) % n
                    w = best_tour[w_idx]
                    if neighbor == v or w == u: continue
                    
                    if dist[u, neighbor] + dist[v, w] < d_uv + dist[neighbor, w] - 1e-9:
                        idx_a, idx_b = i, j
                        if idx_a > idx_b: idx_a, idx_b = idx_b, idx_a
                        # Reverse segment [idx_a+1, idx_b]
                        best_tour[idx_a+1:idx_b+1] = best_tour[idx_a+1:idx_b+1][::-1]
                        for k in range(idx_a + 1, idx_b + 1):
                            pos[best_tour[k]] = k
                        dlb[u] = dlb[v] = dlb[neighbor] = dlb[w] = False
                        node_improved = improved = True
                        break
                
                if node_improved: continue

                # Or-opt (1-node and 2-node segments)
                for segment_len in [1, 2]:
                    if n <= segment_len + 3: continue
                    
                    # Check segment starting at i
                    if i + segment_len > n: continue 
                    
                    seg = best_tour[i:i+segment_len]
                    u_before = best_tour[(i - 1) % n]
                    u_after = best_tour[(i + segment_len) % n]
                    
                    removal_gain = dist[u_before, seg[0]] + dist[seg[-1], u_after] - dist[u_before, u_after]
                    
                    for a in candidates[seg[0]]:
                        a_idx = pos[a]
                        b_idx = (a_idx + 1) % n
                        b = best_tour[b_idx]
                        if a in seg or b in seg or a == u_before: continue
                        
                        if dist[a, seg[0]] + dist[seg[-1], b] - dist[a, b] < removal_gain - 1e-9:
                            if i < a_idx:
                                best_tour = best_tour[:i] + best_tour[i+segment_len:a_idx+1] + seg + best_tour[a_idx+1:]
                            else:
                                best_tour = best_tour[:a_idx+1] + seg + best_tour[a_idx+1:i] + best_tour[i+segment_len:]
                            
                            for k in range(n): pos[best_tour[k]] = k
                            for node in seg: dlb[node] = False
                            dlb[u_before] = dlb[u_after] = dlb[a] = dlb[b] = False
                            node_improved = improved = True
                            break
                    if node_improved: break
                
                if not node_improved:
                    dlb[u] = True
        return best_tour

    def double_bridge(tour):
        if n < 8:
            res = list(tour); random.shuffle(res); return res
        p = sorted(random.sample(range(n), 4))
        return tour[:p[0]] + tour[p[2]:p[3]] + tour[p[1]:p[2]] + tour[p[0]:p[1]] + tour[p[3]:]

    curr_tour = farthest_insertion()
    curr_tour = local_search(curr_tour, start_time + time_limit * 0.3)
    best_tour = list(curr_tour)
    best_len = get_length(best_tour)
    curr_len = best_len

    while time.time() - start_time < time_limit * 0.92:
        perturbed = double_bridge(curr_tour)
        refined = local_search(perturbed, time.time() + 0.08)
        refined_len = get_length(refined)
        
        if refined_len < best_len:
            best_tour = list(refined)
            best_len = refined_len
            curr_tour = list(refined)
            curr_len = refined_len
        elif refined_len < curr_len * 1.005: # Slight threshold for exploration
            curr_tour = list(refined)
            curr_len = refined_len
            
    return best_tour
