import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute Euclidean distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate lists (top K nearest neighbors)
    k_neighbors = min(n - 1, 40)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def get_nn_tour(start_node):
        tour = [0] * n
        tour[0] = start_node
        visited = [False] * n
        visited[start_node] = True
        curr = start_node
        for i in range(1, n):
            next_node = -1
            for neighbor in candidates[curr]:
                if not visited[neighbor]:
                    next_node = neighbor
                    break
            if next_node == -1:
                min_d = 1e18
                for j in range(n):
                    if not visited[j] and dist_matrix[curr, j] < min_d:
                        min_d = dist_matrix[curr, j]
                        next_node = j
            tour[i] = next_node
            visited[next_node] = True
            curr = next_node
        return tour

    def local_search(tour, current_len):
        pos = [0] * n
        for i in range(n):
            pos[tour[i]] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]: continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                u_prev_idx = (i - 1 + n) % n
                u_prev = tour[u_prev_idx]
                
                found_better = False
                for v in candidates[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u or v == u_next or v_next == u:
                        continue
                    
                    # 1. 2-opt move
                    d_curr = dist_matrix[u, u_next] + dist_matrix[v, v_next]
                    d_new = dist_matrix[u, v] + dist_matrix[u_next, v_next]
                    if d_new < d_curr - 1e-9:
                        if i < v_idx:
                            tour[i+1 : v_idx+1] = tour[i+1 : v_idx+1][::-1]
                        else:
                            seg_len = (v_idx - i + n) % n
                            for k in range((seg_len + 1) // 2):
                                idx1, idx2 = (i + 1 + k) % n, (v_idx - k + n) % n
                                tour[idx1], tour[idx2] = tour[idx2], tour[idx1]
                        for k in range(n): pos[tour[k]] = k
                        current_len += (d_new - d_curr)
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_better = improved = True
                        break

                    # 2. Or-opt (Node Re-insertion)
                    d_curr_or = dist_matrix[u_prev, u] + dist_matrix[u, u_next] + dist_matrix[v, v_next]
                    d_new_or = dist_matrix[u_prev, u_next] + dist_matrix[v, u] + dist_matrix[u, v_next]
                    if d_new_or < d_curr_or - 1e-9:
                        node = tour.pop(i)
                        new_v_pos = pos[v]
                        # Adjust insertion index because pop shifted elements
                        insert_at = (new_v_pos + 1) if new_v_pos < i else new_v_pos
                        tour.insert(insert_at % n, node)
                        for k in range(n): pos[tour[k]] = k
                        current_len += (d_new_or - d_curr_or)
                        dlb[u_prev] = dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_better = improved = True
                        break
                
                if not found_better:
                    dlb[u] = True
            if time.time() - start_time > time_limit * 0.98: break
        return tour, current_len

    # Initial best from 3 NN starts
    best_tour, best_len = None, float('inf')
    for start_node in range(min(n, 3)):
        t = get_nn_tour(start_node)
        l = get_tour_length(t)
        t, l = local_search(t, l)
        if l < best_len:
            best_len, best_tour = l, list(t)

    # ILS Loop
    curr_tour, curr_len = list(best_tour), best_len
    # Temperature-like parameter for acceptance
    avg_dist = best_len / n
    
    while time.time() - start_time < time_limit * 0.95:
        # Double bridge kick
        if n < 8: break
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx
        # Segments: [0,a], [a+1,b], [b+1,c], [c+1,d], [d+1, n-1]
        # New: [0,a], [c+1,d], [b+1,c], [a+1,b], [d+1, n-1]
        new_tour = curr_tour[:a+1] + curr_tour[c+1:d+1] + curr_tour[b+1:c+1] + curr_tour[a+1:b+1] + curr_tour[d+1:]
        new_len = get_tour_length(new_tour)
        new_tour, new_len = local_search(new_tour, new_len)
        
        if new_len < curr_len:
            curr_len, curr_tour = new_len, new_tour
            if curr_len < best_len:
                best_len, best_tour = curr_len, list(curr_tour)
        else:
            # Acceptance criterion: accept slightly worse moves to escape local optima
            # Probability decreases as the difference increases
            delta = new_len - curr_len
            if random.random() < np.exp(-delta / (avg_dist * 0.1)):
                curr_len, curr_tour = new_len, new_tour

    return best_tour
