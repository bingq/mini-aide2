import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))
    
    # Precompute candidate lists (nearest neighbors) for each node
    k_neighbors = min(n - 1, 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = list(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            best_d = float('inf')
            best_idx = -1
            for i, neighbor in enumerate(unvisited):
                d = dist_matrix[current, neighbor]
                if d < best_d:
                    best_d = d
                    best_idx = i
            current = unvisited.pop(best_idx)
            tour.append(current)
        return tour

    def local_search(tour, pos):
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                node_i = tour[i]
                if dlb[node_i]:
                    continue
                
                i_next = (i + 1) % n
                node_i_next = tour[i_next]
                
                found_move = False
                # 2-opt using candidate list
                for node_j in candidates[node_i]:
                    j = pos[node_j]
                    j_next = (j + 1) % n
                    node_j_next = tour[j_next]
                    
                    if node_j == node_i_next or node_j_next == node_i:
                        continue
                    
                    d_curr = dist_matrix[node_i, node_i_next] + dist_matrix[node_j, node_j_next]
                    d_new = dist_matrix[node_i, node_j] + dist_matrix[node_i_next, node_j_next]
                    
                    if d_new < d_curr - 1e-7:
                        # Standardize i < j for segment reversal
                        idx1, idx2 = (i, j) if i < j else (j, i)
                        tour[idx1+1:idx2+1] = tour[idx1+1:idx2+1][::-1]
                        for k in range(idx1 + 1, idx2 + 1):
                            pos[tour[k]] = k
                        
                        dlb[node_i] = dlb[node_i_next] = dlb[node_j] = dlb[node_j_next] = False
                        improved = found_move = True
                        break
                
                if found_move: continue

                # Or-opt (Node re-insertion)
                i_prev = (i - 1) % n
                node_i_prev = tour[i_prev]
                remove_cost = dist_matrix[node_i_prev, node_i] + dist_matrix[node_i, node_i_next] - dist_matrix[node_i_prev, node_i_next]
                
                for node_j in candidates[node_i]:
                    j = pos[node_j]
                    j_next = (j + 1) % n
                    node_j_next = tour[j_next]
                    if j == i or j == i_prev: continue
                    
                    gain = remove_cost - (dist_matrix[node_j, node_i] + dist_matrix[node_i, node_j_next] - dist_matrix[node_j, node_j_next])
                    if gain > 1e-7:
                        node = tour.pop(i)
                        insert_at = pos[node_j]
                        # Adjust insertion point if we removed a node before it
                        if i < insert_at:
                            tour.insert(insert_at, node)
                        else:
                            tour.insert(insert_at + 1, node)
                        
                        # Update positions only for the affected range
                        for k in range(min(i, insert_at), max(i, insert_at) + 1):
                            pos[tour[k]] = k
                        
                        dlb[node_i_prev] = dlb[node_i] = dlb[node_i_next] = dlb[node_j] = dlb[node_j_next] = False
                        improved = found_move = True
                        break
                
                if not found_move:
                    dlb[node_i] = True
            
            if time.time() - start_time > time_limit * 0.7:
                break
        return tour

    def double_bridge_kick(tour):
        n_t = len(tour)
        indices = sorted(np.random.choice(range(n_t), 4, replace=False))
        a, b, c, d = indices
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    best_tour = nearest_neighbor()
    pos = [0] * n
    for idx, node in enumerate(best_tour):
        pos[node] = idx
        
    best_tour = local_search(best_tour, pos)
    best_len = get_tour_length(best_tour)
    
    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.85:
        curr_tour = double_bridge_kick(best_tour[:])
        curr_pos = [0] * n
        for idx, node in enumerate(curr_tour):
            curr_pos[node] = idx
            
        curr_tour = local_search(curr_tour, curr_pos)
        curr_len = get_tour_length(curr_tour)
        
        if curr_len < best_len:
            best_tour = curr_tour
            best_len = curr_len
            
    return best_tour
