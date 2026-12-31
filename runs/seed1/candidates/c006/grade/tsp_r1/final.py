import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    x = points[:, 0]
    y = points[:, 1]
    dist_matrix = np.sqrt((x[:, np.newaxis] - x[np.newaxis, :])**2 + 
                          (y[:, np.newaxis] - y[np.newaxis, :])**2)

    # Candidate list: nearest neighbors for each city
    k_neighbors = min(n - 1, 25)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        d = dist_matrix[tour[:-1], tour[1:]].sum()
        d += dist_matrix[tour[-1], tour[0]]
        return d

    def fast_2opt(tour, length, dlb):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if dlb[tour[i]]:
                    continue
                
                u = tour[i]
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                best_delta = -1e-9
                best_swap = None
                
                for v in candidates[u]:
                    j = pos[v]
                    v_next_idx = (j + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v == tour[(i - 1) % n]:
                        continue
                    
                    # 2-opt swap: replace (u, u_next) and (v, v_next) with (u, v) and (u_next, v_next)
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_u_unext + dist_matrix[v, v_next])
                    
                    if delta < best_delta:
                        best_delta = delta
                        best_swap = (i, j)
                
                if best_swap:
                    i_idx, j_idx = best_swap
                    # Standardize indices so i_idx < j_idx
                    if i_idx > j_idx:
                        i_idx, j_idx = j_idx, i_idx
                    
                    # Reverse segment tour[i+1 : j+1]
                    tour[i_idx+1 : j_idx+1] = tour[i_idx+1 : j_idx+1][::-1]
                    
                    # Update positions and clear DLB
                    for k in range(i_idx + 1, j_idx + 1):
                        node_k = tour[k]
                        pos[node_k] = k
                        dlb[node_k] = False
                    dlb[tour[i_idx]] = False
                    dlb[tour[(j_idx + 1) % n]] = False
                    
                    length += best_delta
                    improved = True
                else:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.95:
                break
        return tour, length

    # Initial solution: Nearest Neighbor
    unvisited = bytearray([1] * n)
    tour = [0]
    unvisited[0] = 0
    curr = 0
    for _ in range(n - 1):
        # Find nearest unvisited
        dists = dist_matrix[curr]
        best_d = 1e18
        next_node = -1
        for i in range(n):
            if unvisited[i] and dists[i] < best_d:
                best_d = dists[i]
                next_node = i
        tour.append(next_node)
        unvisited[next_node] = 0
        curr = next_node

    # Initial Local Search
    dlb = bytearray([0] * n)
    current_tour, current_len = fast_2opt(tour, get_tour_length(tour), dlb)
    best_tour, best_len = list(current_tour), current_len

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        # Double-bridge kick (4-opt)
        if n < 8: break
        pts = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = pts[0], pts[1], pts[2]
        # Tour: A-B-C-D -> A-D-C-B
        kicked_tour = current_tour[:a] + current_tour[c:] + current_tour[b:c] + current_tour[a:b]
        
        dlb = bytearray([0] * n)
        new_tour, new_len = fast_2opt(kicked_tour, get_tour_length(kicked_tour), dlb)
        
        if new_len < current_len:
            current_tour, current_len = new_tour, new_len
            if current_len < best_len:
                best_tour, best_len = list(current_tour), current_len
        elif np.random.random() < 0.05: # Probabilistic acceptance to escape
            current_tour, current_len = new_tour, new_len

    return best_tour
