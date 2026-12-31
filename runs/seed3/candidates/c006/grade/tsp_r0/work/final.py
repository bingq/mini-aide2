import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))
    
    # Precompute candidate lists (30 nearest neighbors)
    k_neighbors = min(30, n - 1)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_nn_tour(start_node):
        tour = np.zeros(n, dtype=int)
        tour[0] = start_node
        visited = np.zeros(n, dtype=bool)
        visited[start_node] = True
        curr = start_node
        for i in range(1, n):
            dists = dist_matrix[curr]
            best_d = 1e18
            best_node = -1
            # Simple search for speed
            for next_node in range(n):
                if not visited[next_node]:
                    if dists[next_node] < best_d:
                        best_d = dists[next_node]
                        best_node = next_node
            curr = best_node
            visited[curr] = True
            tour[i] = curr
        return tour

    def get_tour_len(t):
        return dist_matrix[t[:-1], t[1:]].sum() + dist_matrix[t[-1], t[0]]

    def fast_two_opt(tour, current_len, inv_tour, dlb):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                node_i = tour[i]
                if dlb[node_i]:
                    continue
                
                if time.time() - start_time > time_limit * 0.95:
                    return tour, current_len
                
                i_next = (i + 1) % n
                node_inext = tour[i_next]
                dist_i_inext = dist_matrix[node_i, node_inext]
                
                found_improvement = False
                for node_j in candidates[node_i]:
                    j = inv_tour[node_j]
                    j_next = (j + 1) % n
                    node_jnext = tour[j_next]
                    
                    if i == j or i_next == j or i == j_next:
                        continue
                    
                    gain = (dist_matrix[node_i, node_j] + dist_matrix[node_inext, node_jnext]) - \
                           (dist_i_inext + dist_matrix[node_j, node_jnext])
                    
                    if gain < -1e-7:
                        # Standard 2-opt swap: reverse segment between i+1 and j
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                            for k in range(i + 1, j + 1):
                                inv_tour[tour[k]] = k
                        else:
                            part = np.concatenate((tour[i+1:], tour[:j+1]))[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                            for k in range(i + 1, n): inv_tour[tour[k]] = k
                            for k in range(0, j + 1): inv_tour[tour[k]] = k
                        
                        current_len += gain
                        dlb[node_i] = dlb[node_inext] = dlb[node_j] = dlb[node_jnext] = False
                        found_improvement = True
                        improved = True
                        node_inext = tour[i_next]
                        dist_i_inext = dist_matrix[node_i, node_inext]

                if not found_improvement:
                    dlb[node_i] = True
        return tour, current_len

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = p[0], p[1], p[2]
        # Returns tour segments: A-D-C-B
        return np.concatenate((tour[:i], tour[k:], tour[j:k], tour[i:j])), [tour[i-1], tour[i], tour[j-1], tour[j], tour[k-1], tour[k], tour[-1], tour[0]]

    # Initialization
    best_tour = None
    best_len = 1e18
    for start_node in range(0, n, max(1, n // 10)):
        tour = get_nn_tour(start_node)
        t_len = get_tour_len(tour)
        if t_len < best_len:
            best_len = t_len
            best_tour = tour

    inv_tour = np.zeros(n, dtype=int)
    for idx, node in enumerate(best_tour):
        inv_tour[node] = idx
    dlb = np.zeros(n, dtype=bool)
    
    best_tour, best_len = fast_two_opt(best_tour, best_len, inv_tour, dlb)
    
    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.92:
        kicked_tour, affected_nodes = double_bridge_kick(best_tour)
        kicked_len = get_tour_len(kicked_tour)
        
        curr_inv = np.zeros(n, dtype=int)
        for idx, node in enumerate(kicked_tour):
            curr_inv[node] = idx
        
        # Selective DLB reset: only nodes near the 4 broken edges
        curr_dlb = np.ones(n, dtype=bool)
        for node in affected_nodes:
            curr_dlb[node] = False
        
        new_tour, new_len = fast_two_opt(kicked_tour, kicked_len, curr_inv, curr_dlb)
        
        if new_len < best_len:
            best_tour, best_len = new_tour, new_len
            inv_tour = curr_inv
            
    return best_tour.tolist()
