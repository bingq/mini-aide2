import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dists = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))

    # Nearest Neighbor Initial Tour
    def get_nn_tour(start_node):
        tour = [start_node]
        visited = [False] * n
        visited[start_node] = True
        curr = start_node
        for _ in range(n - 1):
            best_d = float('inf')
            next_node = -1
            d_row = dists[curr]
            for i in range(n):
                if not visited[i] and d_row[i] < best_d:
                    best_d = d_row[i]
                    next_node = i
            tour.append(next_node)
            visited[next_node] = True
            curr = next_node
        return tour

    # Precompute neighbors
    num_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dists, axis=1)[:, 1:num_neighbors + 1]

    def get_tour_len(tour):
        length = 0.0
        for i in range(n):
            length += dists[tour[i], tour[(i + 1) % n]]
        return length

    def two_opt(tour, pos, dlb):
        improved = True
        iteration_limit = n * 10 # Safety break
        it = 0
        while improved and it < iteration_limit:
            improved = False
            it += 1
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                improved_u = False
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                d_uv = dists[u, v]
                
                for w in neighbors[u]:
                    j = pos[w]
                    # 2-opt candidates: (u, v) and (w, x) -> (u, w) and (v, x)
                    # The segment to reverse is between v and w.
                    x_idx = (j + 1) % n
                    x = tour[x_idx]
                    
                    if x == u or w == v:
                        continue
                    
                    d_wx = dists[w, x]
                    d_uw = dists[u, w]
                    d_vx = dists[v, x]
                    
                    if d_uw + d_vx < d_uv + d_wx - 1e-9:
                        # Reverse segment from v to w
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            # Wrap around case
                            seg_len = (j - i + n) % n
                            indices = [(i + 1 + k) % n for k in range(seg_len)]
                            rev_nodes = [tour[idx] for idx in reversed(indices)]
                            for k, idx in enumerate(indices):
                                tour[idx] = rev_nodes[k]
                        
                        # Update positions
                        for k in range(n):
                            pos[tour[k]] = k
                            
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        improved = True
                        improved_u = True
                        # Refresh d_uv for the new edge
                        v = tour[u_next_idx]
                        d_uv = dists[u, v]
                
                if not improved_u:
                    dlb[u] = True
            if time.time() - start_time > time_limit * 0.85:
                break
        return tour

    def double_bridge_kick(tour):
        size = n // 4
        if size < 2: return tour[:]
        a, b, c, d = sorted(random.sample(range(n), 4))
        # Segments: [0..a], [a+1..b], [b+1..c], [c+1..d], [d+1..n-1]
        # Reorder to: [0..a], [c+1..d], [b+1..c], [a+1..b], [d+1..n-1]
        t = tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]
        return t

    # Initial solution
    best_tour = get_nn_tour(0)
    best_len = get_tour_len(best_tour)
    
    curr_tour = list(best_tour)
    pos = [0] * n
    for i, node in enumerate(curr_tour):
        pos[node] = i
    
    dlb = [False] * n
    curr_tour = two_opt(curr_tour, pos, dlb)
    curr_len = get_tour_len(curr_tour)
    
    if curr_len < best_len:
        best_len = curr_len
        best_tour = list(curr_tour)

    # ILS Loop
    while time.time() - start_time < time_limit * 0.9:
        # Kick
        kicked_tour = double_bridge_kick(best_tour)
        k_pos = [0] * n
        for i, node in enumerate(kicked_tour):
            k_pos[node] = i
        
        # Local Search
        dlb = [False] * n
        new_tour = two_opt(kicked_tour, k_pos, dlb)
        new_len = get_tour_len(new_tour)
        
        if new_len < best_len:
            best_len = new_len
            best_tour = list(new_tour)
            
    return best_tour
