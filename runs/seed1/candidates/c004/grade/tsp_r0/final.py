import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_sq = np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1)
    dists = np.sqrt(dist_sq)

    # Precompute neighbor lists (candidate set)
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_sq, axis=1)[:, 1:k_neighbors+1]

    def get_nn_tour(start_node):
        tour = np.zeros(n, dtype=np.int32)
        visited = np.zeros(n, dtype=bool)
        tour[0] = start_node
        visited[start_node] = True
        curr = start_node
        for i in range(1, n):
            d_row = dist_sq[curr]
            best_d = 1e18
            nxt = -1
            # Search for nearest unvisited
            for j in range(n):
                if not visited[j] and d_row[j] < best_d:
                    best_d = d_row[j]
                    nxt = j
            tour[i] = nxt
            visited[nxt] = True
            curr = nxt
        return tour

    def get_length(t):
        return dists[t[:-1], t[1:]].sum() + dists[t[-1], t[0]]

    def two_opt(tour, length, dlb):
        pos = np.zeros(n, dtype=np.int32)
        for i in range(n):
            pos[tour[i]] = i
        
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dists[u, v]
                
                node_improved = False
                for w in neighbors[u]:
                    w_idx = pos[w]
                    if w == u or w == v:
                        continue
                    
                    # Target edge is (w, z)
                    w_next_idx = (w_idx + 1) % n
                    z = tour[w_next_idx]
                    if z == u:
                        continue
                    
                    # Current edges: (u,v), (w,z). New edges: (u,w), (v,z)
                    delta = (dists[u, w] + dists[v, z]) - (dist_uv + dists[w, z])
                    
                    if delta < -1e-7:
                        # Reverse segment between v and w
                        if u_next_idx < w_idx:
                            tour[u_next_idx : w_idx + 1] = tour[u_next_idx : w_idx + 1][::-1]
                        else:
                            # Wrap around reversal: reverse the shorter part or just rotate
                            # For simplicity, rotate tour to make u_next_idx < w_idx
                            tour = np.roll(tour, -u_next_idx)
                            new_w_idx = (w_idx - u_next_idx) % n
                            tour[0 : new_w_idx + 1] = tour[0 : new_w_idx + 1][::-1]
                        
                        # Update positions
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        length += delta
                        improved = True
                        node_improved = True
                        dlb[u] = dlb[v] = dlb[w] = dlb[z] = False
                        # Update v for the new tour configuration
                        u_next_idx = (pos[u] + 1) % n
                        v = tour[u_next_idx]
                        dist_uv = dists[u, v]
                
                if not node_improved:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.9:
                break
        return tour, length

    def double_bridge_kick(tour):
        # 4-opt kick: split into 4 segments and reorder
        idx = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = idx
        return np.concatenate([tour[:a], tour[b:c], tour[a:b], tour[c:]])

    # Initial solution: try a few NN starts
    best_tour = None
    best_len = 1e18
    for start_node in [0, n//3, 2*n//3]:
        t = get_nn_tour(start_node)
        l = get_length(t)
        dlb = np.zeros(n, dtype=bool)
        t, l = two_opt(t, l, dlb)
        if l < best_len:
            best_len = l
            best_tour = t

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.92:
        curr_tour = double_bridge_kick(best_tour.copy())
        curr_len = get_length(curr_tour)
        dlb = np.zeros(n, dtype=bool)
        curr_tour, curr_len = two_opt(curr_tour, curr_len, dlb)
        
        if curr_len < best_len:
            best_len = curr_len
            best_tour = curr_tour

    return best_tour.tolist()
