import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute neighbor list (top K nearest neighbors)
    K = min(n - 1, 50)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def get_nn_tour(start_node):
        tour = [start_node]
        unvisited = list(range(n))
        unvisited.remove(start_node)
        while unvisited:
            curr = tour[-1]
            dists = dist_matrix[curr, unvisited]
            next_idx = np.argmin(dists)
            tour.append(unvisited.pop(next_idx))
        return tour

    def local_search(tour, tour_len):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                found_move = False
                # 1. 2-opt search
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v == tour[(i - 1) % n]:
                        continue
                    
                    d_curr = dist_u_unext + dist_matrix[v, v_next]
                    d_new = dist_matrix[u, v] + dist_matrix[u_next, v_next]
                    
                    if d_new < d_curr - 1e-9:
                        idx1, idx2 = i, v_idx
                        if idx1 > idx2: idx1, idx2 = idx2, idx1
                        # Reverse segment tour[idx1+1 : idx2+1]
                        tour[idx1+1:idx2+1] = tour[idx1+1:idx2+1][::-1]
                        for k in range(idx1 + 1, idx2 + 1):
                            pos[tour[k]] = k
                        tour_len += (d_new - d_curr)
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_move = improved = True
                        break
                
                if not found_move:
                    # 2. Or-opt: Relocate single node u
                    u_prev = tour[(i - 1) % n]
                    dist_reloc = dist_matrix[u_prev, u] + dist_u_unext
                    for v in neighbors[u]:
                        v_idx = pos[v]
                        v_next = tour[(v_idx + 1) % n]
                        if v == u or v == u_prev: continue
                        
                        gain = dist_reloc + dist_matrix[v, v_next] - (dist_matrix[u_prev, u_next] + dist_matrix[v, u] + dist_matrix[u, v_next])
                        if gain > 1e-9:
                            node = tour.pop(i)
                            new_v_idx = pos[v]
                            # Adjust insertion index if the pop shifted the target position
                            insert_at = (new_v_idx + 1) if new_v_idx < i else new_v_idx
                            tour.insert(insert_at % n, node)
                            # Update positions efficiently for the affected range
                            low, high = min(i, insert_at), max(i, insert_at)
                            for k in range(low, high + 1):
                                pos[tour[k % n]] = k % n
                            tour_len -= gain
                            dlb[u] = dlb[u_prev] = dlb[u_next] = dlb[v] = False
                            found_move = improved = True
                            break
                
                if not found_move:
                    dlb[u] = True
                
                if time.time() - start_time > time_limit * 0.95:
                    return tour, tour_len
        return tour, tour_len

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    # Multi-start Nearest Neighbor
    best_tour, best_len = None, float('inf')
    num_starts = max(1, n // 12)
    for start_node in range(0, n, max(1, n // num_starts)):
        curr = get_nn_tour(start_node)
        curr_len = get_tour_length(curr)
        if curr_len < best_len:
            best_tour, best_len = curr, curr_len
            
    best_tour, best_len = local_search(best_tour, best_len)
    curr_tour, curr_len = list(best_tour), best_len

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.85:
        kicked_tour = double_bridge_kick(list(curr_tour))
        new_tour, new_len = local_search(kicked_tour, get_tour_length(kicked_tour))
        
        if new_len < curr_len:
            curr_tour, curr_len = new_tour, new_len
            if curr_len < best_len:
                best_tour, best_len = list(curr_tour), curr_len
        elif np.random.random() < 0.025: # Acceptance probability for diversification
            curr_tour, curr_len = new_tour, new_len

    return best_tour
