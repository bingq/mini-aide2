import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 4:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :]) ** 2, axis=-1))
    
    # Precompute candidate list (nearest neighbors)
    num_candidates = min(n - 1, 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:num_candidates + 1]

    def get_length(tour):
        L = 0.0
        for i in range(n):
            L += dist_matrix[tour[i], tour[(i + 1) % n]]
        return L

    def nearest_neighbor():
        tour = [0]
        unvisited = set(range(1, n))
        curr = 0
        while unvisited:
            nxt = -1
            min_d = float('inf')
            for v in unvisited:
                d = dist_matrix[curr, v]
                if d < min_d:
                    min_d = d
                    nxt = v
            tour.append(nxt)
            unvisited.remove(nxt)
            curr = nxt
        return tour

    def two_opt(tour, dl_bits):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dl_bits[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dist_matrix[u, v]
                
                found_improvement = False
                for w in candidates[u]:
                    if w == v: continue
                    dist_uw = dist_matrix[u, w]
                    if dist_uw >= dist_uv:
                        continue
                    
                    w_idx = pos[w]
                    x_idx = (w_idx + 1) % n
                    x = tour[x_idx]
                    
                    # 2-opt condition: d(u,v) + d(w,x) > d(u,w) + d(v,x)
                    if dist_uv + dist_matrix[w, x] > dist_uw + dist_matrix[v, x] + 1e-9:
                        # Perform 2-opt swap
                        if i < w_idx:
                            tour[i+1:w_idx+1] = tour[i+1:w_idx+1][::-1]
                        else:
                            # Wrap around swap
                            part = (tour[i+1:] + tour[:w_idx+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:w_idx+1] = part[split:]
                        
                        # Update positions and DL bits
                        for k in range(n): pos[tour[k]] = k
                        dl_bits[u] = dl_bits[v] = dl_bits[w] = dl_bits[x] = False
                        improved = True
                        found_improvement = True
                        break
                
                if not found_improvement:
                    dl_bits[u] = True
            
            if time.time() - start_time > time_limit * 0.9:
                break
        return tour

    def double_bridge(tour):
        # 4-opt kick (double bridge)
        n = len(tour)
        p = sorted(random.sample(range(n), 4))
        a, b, c, d = p[0], p[1], p[2], p[3]
        return tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]

    # Initial solution
    current_tour = nearest_neighbor()
    dl_bits = [False] * n
    current_tour = two_opt(current_tour, dl_bits)
    current_len = get_length(current_tour)
    
    best_tour = list(current_tour)
    best_len = current_len

    # ILS Loop
    while time.time() - start_time < time_limit * 0.95:
        # Perturb
        kicked_tour = double_bridge(current_tour)
        # Local Search
        dl_bits = [False] * n
        refined_tour = two_opt(kicked_tour, dl_bits)
        refined_len = get_length(refined_tour)
        
        # Acceptance Criterion (Simple Hill Climbing / Basic ILS)
        if refined_len < current_len:
            current_tour = refined_tour
            current_len = refined_len
            if refined_len < best_len:
                best_tour = list(refined_tour)
                best_len = refined_len
        elif random.random() < 0.02: # Small probability to accept worse to escape
            current_tour = refined_tour
            current_len = refined_len

    return best_tour
