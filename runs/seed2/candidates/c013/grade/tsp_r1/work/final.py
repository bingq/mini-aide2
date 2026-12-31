import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))

    # Precompute candidate lists (25 nearest neighbors for speed/quality balance)
    K = min(n - 1, 25)
    candidate_lists = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = [True] * n
        tour = [0]
        unvisited[0] = False
        for _ in range(n - 1):
            curr = tour[-1]
            best_node = -1
            for neighbor in candidate_lists[curr]:
                if unvisited[neighbor]:
                    best_node = neighbor
                    break
            if best_node == -1:
                min_d = float('inf')
                for node in range(n):
                    if unvisited[node]:
                        d = dist_matrix[curr, node]
                        if d < min_d:
                            min_d = d
                            best_node = node
            tour.append(best_node)
            unvisited[best_node] = False
        return tour

    def local_search(tour, length):
        tour_pos = [0] * n
        for idx, node in enumerate(tour):
            tour_pos[node] = idx
        
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                node_i = tour[i]
                if dlb[node_i]:
                    continue
                
                found_move = False
                i_next = (i + 1) % n
                node_i_next = tour[i_next]
                d_ii_next = dist_matrix[node_i, node_i_next]

                # 1. 2-opt moves
                for node_j in candidate_lists[node_i]:
                    j = tour_pos[node_j]
                    if j == i or j == (i - 1) % n or j == i_next:
                        continue
                    j_next = (j + 1) % n
                    node_j_next = tour[j_next]
                    
                    gain = (dist_matrix[node_i, node_j] + dist_matrix[node_i_next, node_j_next] 
                            - d_ii_next - dist_matrix[node_j, node_j_next])
                    
                    if gain < -1e-9:
                        a, b = (i + 1), j
                        if a < b:
                            tour[a:b+1] = tour[a:b+1][::-1]
                        else:
                            tmp = (tour[a:] + tour[:b+1])[::-1]
                            tour[a:] = tmp[:n-a]
                            tour[:b+1] = tmp[n-a:]
                        length += gain
                        for k in range(n): tour_pos[tour[k]] = k
                        dlb[node_i] = dlb[node_i_next] = dlb[node_j] = dlb[node_j_next] = False
                        found_move = True
                        break
                
                if found_move:
                    improved = True
                    continue

                # 2. Or-opt (Relocation of segments of length 1, 2, or 3)
                for segment_len in [1, 2, 3]:
                    if n <= segment_len + 3: continue
                    
                    i_end = (i + segment_len - 1) % n
                    i_post = (i + segment_len) % n
                    i_prev = (i - 1) % n
                    
                    node_i_start = tour[i]
                    node_i_end = tour[i_end]
                    node_i_prev = tour[i_prev]
                    node_i_post = tour[i_post]
                    
                    cost_rem = (dist_matrix[node_i_prev, node_i_post] 
                                - dist_matrix[node_i_prev, node_i_start] 
                                - dist_matrix[node_i_end, node_i_post])
                    
                    for node_j in candidate_lists[node_i_start]:
                        j = tour_pos[node_j]
                        # Check if j is inside or immediately before the segment
                        is_invalid = False
                        for k in range(segment_len + 1):
                            if j == (i + k - 1) % n:
                                is_invalid = True
                                break
                        if is_invalid: continue
                        
                        j_next = (j + 1) % n
                        node_j_next = tour[j_next]
                        
                        gain = (cost_rem + dist_matrix[node_j, node_i_start] 
                                + dist_matrix[node_i_end, node_j_next] 
                                - dist_matrix[node_j, node_j_next])
                        
                        if gain < -1e-9:
                            if i + segment_len <= n:
                                segment = tour[i:i+segment_len]
                                del tour[i:i+segment_len]
                            else:
                                segment = tour[i:] + tour[:i_post]
                                del tour[i:]
                                del tour[:i_post]
                            
                            new_j_idx = tour.index(node_j)
                            tour[new_j_idx+1:new_j_idx+1] = segment
                            
                            length += gain
                            for k in range(n): tour_pos[tour[k]] = k
                            dlb[node_i_start] = dlb[node_i_prev] = dlb[node_i_post] = dlb[node_j] = dlb[node_j_next] = False
                            found_move = True
                            break
                    if found_move: break
                
                if found_move:
                    improved = True
                else:
                    dlb[node_i] = True
            
            if time.time() - start_time > time_limit * 0.85:
                break
        return tour, length

    def double_bridge_kick(tour):
        if n < 8: return tour[1:] + tour[:1]
        p = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = p
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial Solution
    curr_tour = nearest_neighbor()
    curr_len = get_tour_length(curr_tour)
    curr_tour, curr_len = local_search(curr_tour, curr_len)
    
    best_tour = list(curr_tour)
    best_len = curr_len
    
    # SA-ILS
    initial_T = 0.02 * best_len / n
    T = initial_T
    
    while time.time() - start_time < time_limit * 0.95:
        kicked = double_bridge_kick(curr_tour)
        new_tour, new_len = local_search(kicked, get_tour_length(kicked))
        
        if new_len < curr_len or np.random.random() < np.exp((curr_len - new_len) / T):
            curr_tour = new_tour
            curr_len = new_len
            if curr_len < best_len:
                best_len = curr_len
                best_tour = list(curr_tour)
        
        elapsed = time.time() - start_time
        T = initial_T * (1.0 - elapsed / time_limit)
        if T < 1e-8: T = 1e-8

    return best_tour
