import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points
    dist_matrix = np.sqrt(((coords[:, np.newaxis, :] - coords[np.newaxis, :, :]) ** 2).sum(axis=2))
    
    # Precompute candidate lists (40 nearest neighbors)
    num_candidates = min(n - 1, 40)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:num_candidates + 1].tolist()

    def get_nn_tour(start_node):
        tour = [start_node]
        unvisited = np.ones(n, dtype=bool)
        unvisited[start_node] = False
        curr = start_node
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            # Mask visited nodes with infinity
            masked_dists = np.where(unvisited, dists, np.inf)
            nxt = np.argmin(masked_dists)
            tour.append(int(nxt))
            unvisited[nxt] = False
            curr = nxt
        return tour

    def get_tour_len(tour):
        length = 0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def fast_2opt(tour, current_len, dlb, pos):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > time_limit * 0.92:
                    return tour, current_len
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                found_improvement = False
                for v in candidates[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                        
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-7:
                        idx1, idx2 = i + 1, v_idx
                        if idx1 > idx2:
                            idx1, idx2 = v_next_idx, i
                        
                        tour[idx1 : idx2 + 1] = tour[idx1 : idx2 + 1][::-1]
                        for k in range(idx1, idx2 + 1):
                            pos[tour[k]] = k
                        
                        current_len += delta
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_improvement = True
                        improved = True
                        break
                
                if not found_improvement:
                    dlb[u] = True
        return tour, current_len

    def double_bridge_kick(tour):
        # Returns new tour and the indices of the 8 nodes affected by the 4 edge swaps
        indices = sorted(random.sample(range(n), 4))
        a, b, c, d = indices
        new_tour = tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]
        affected_nodes = [tour[a-1], tour[a], tour[b-1], tour[b], tour[c-1], tour[c], tour[d-1], tour[d%n]]
        return new_tour, affected_nodes

    # Multi-start Nearest Neighbor Initialization
    best_tour = None
    best_len = float('inf')
    num_starts = min(n, 15)
    for start_node in np.linspace(0, n-1, num_starts, dtype=int):
        candidate_tour = get_nn_tour(start_node)
        candidate_len = get_tour_len(candidate_tour)
        if candidate_len < best_len:
            best_tour = candidate_tour
            best_len = candidate_len

    # Initial Local Search
    dlb = [False] * n
    pos = [0] * n
    for i, node in enumerate(best_tour):
        pos[node] = i
    best_tour, best_len = fast_2opt(best_tour, best_len, dlb, pos)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.88:
        kicked_tour, affected_nodes = double_bridge_kick(list(best_tour))
        kicked_len = get_tour_len(kicked_tour)
        
        # Only reset DLB for nodes affected by the kick to save time
        for node in affected_nodes:
            dlb[node] = False
            
        new_pos = [0] * n
        for i, node in enumerate(kicked_tour):
            new_pos[node] = i
            
        new_tour, new_len = fast_2opt(kicked_tour, kicked_len, dlb, new_pos)
        
        if new_len < best_len:
            best_tour, best_len = new_tour, new_len
            pos = new_pos

    return best_tour
