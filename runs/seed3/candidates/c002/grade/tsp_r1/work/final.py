import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))
    
    # Candidate lists: 40 nearest neighbors for each node
    k_neighbors = min(n - 1, 40)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1].tolist()

    def get_nn_tour(start_node):
        tour = [start_node]
        visited = [False] * n
        visited[start_node] = True
        curr = start_node
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            best_dist = 1e18
            nxt = -1
            for i in range(n):
                if not visited[i] and dists[i] < best_dist:
                    best_dist = dists[i]
                    nxt = i
            tour.append(nxt)
            visited[nxt] = True
            curr = nxt
        return tour

    def fast_2opt(tour, dl_bits):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dl_bits[u]: continue
                
                v_idx = (i + 1) % n
                v = tour[v_idx]
                dist_uv = dist_matrix[u, v]
                
                found_for_u = False
                for x in candidates[u]:
                    dist_ux = dist_matrix[u, x]
                    if dist_ux >= dist_uv: continue
                    
                    x_idx = pos[x]
                    y_idx = (x_idx + 1) % n
                    y = tour[y_idx]
                    
                    if y == u or y == v: continue
                    
                    # 2-opt move: replace (u,v) and (x,y) with (u,x) and (v,y)
                    if dist_ux + dist_matrix[v, y] < dist_uv + dist_matrix[x, y]:
                        # Reverse segment between v and x
                        # Ensure contiguous slice by handling wrap-around
                        if i < x_idx:
                            tour[i+1:x_idx+1] = tour[i+1:x_idx+1][::-1]
                            for k in range(i + 1, x_idx + 1):
                                pos[tour[k]] = k
                        else:
                            # Wrap around: reverse the part from i+1 to end and start to x_idx
                            # To keep it simple, we rotate the tour then reverse
                            # But for n=300, a simple list slice is often fast enough
                            part = (tour[i+1:] + tour[:x_idx+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:x_idx+1] = part[split:]
                            for k in range(n):
                                pos[tour[k]] = k
                        
                        dl_bits[u] = dl_bits[v] = dl_bits[x] = dl_bits[y] = False
                        improved = True
                        found_for_u = True
                        break
                
                if not found_for_u:
                    dl_bits[u] = True
            if time.time() - start_time > time_limit * 0.92: break
        return tour

    def double_bridge_kick(tour):
        # Random 4-opt move (double bridge)
        a, b, c, d = sorted(random.sample(range(n), 4))
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    def get_len(t):
        L = 0.0
        for i in range(n):
            L += dist_matrix[t[i], t[(i+1)%n]]
        return L

    # Initial solution
    best_tour = get_nn_tour(0)
    dl_bits = [False] * n
    best_tour = fast_2opt(best_tour, dl_bits)
    best_len = get_len(best_tour)
    
    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.92:
        curr_tour = double_bridge_kick(list(best_tour))
        dl_bits = [False] * n
        curr_tour = fast_2opt(curr_tour, dl_bits)
        curr_len = get_len(curr_tour)
        
        if curr_len < best_len:
            best_len = curr_len
            best_tour = curr_tour
            
    return best_tour
