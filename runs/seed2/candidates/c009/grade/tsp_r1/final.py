import numpy as np
import time
import math

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 4:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))
    
    # Precompute candidate lists (20 nearest neighbors for each node)
    k_neighbors = min(20, n - 1)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_dist = float('inf')
            next_node = -1
            for neighbor in candidates[curr]:
                if not visited[neighbor]:
                    d = dist_matrix[curr, neighbor]
                    if d < best_dist:
                        best_dist = d
                        next_node = neighbor
            if next_node == -1:
                for i in range(n):
                    if not visited[i]:
                        d = dist_matrix[curr, i]
                        if d < best_dist:
                            best_dist = d
                            next_node = i
            tour.append(next_node)
            visited[next_node] = True
        return tour

    def local_search(tour, pos):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            # 2-opt
            for i in range(n):
                if dlb[i]: continue
                u = tour[i]
                i_next = (i + 1) % n
                u_next = tour[i_next]
                d_u_unext = dist_matrix[u, u_next]
                
                found_2opt = False
                for v in candidates[u]:
                    j = pos[v]
                    j_next = (j + 1) % n
                    v_next = tour[j_next]
                    if v == u_next or v_next == u: continue
                    
                    # 2-opt swap: (u, u_next), (v, v_next) -> (u, v), (u_next, v_next)
                    if d_u_unext + dist_matrix[v, v_next] > dist_matrix[u, v] + dist_matrix[u_next, v_next] + 1e-9:
                        # Reverse the segment between i_next and j
                        a, b = i_next, j
                        if a > b: a, b = j_next, i
                        tour[a:b+1] = tour[a:b+1][::-1]
                        for k in range(a, b + 1): pos[tour[k]] = k
                        dlb[i] = dlb[i_next] = dlb[j] = dlb[j_next] = False
                        improved = found_2opt = True
                        break
                
                if found_2opt: continue

                # Or-opt (1-node re-insertion)
                # Try moving u_next to a new position
                prev_u = tour[(i - 1) % n]
                u_curr = tour[i]
                next_u = tour[(i + 1) % n]
                # Cost to remove u_curr
                removal_gain = dist_matrix[prev_u, u_curr] + dist_matrix[u_curr, next_u] - dist_matrix[prev_u, next_u]
                
                for v in candidates[u_curr]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    if v == prev_u or v == next_u or v == u_curr: continue
                    
                    insertion_cost = dist_matrix[v, u_curr] + dist_matrix[u_curr, v_next] - dist_matrix[v, v_next]
                    if removal_gain > insertion_cost + 1e-9:
                        node = tour.pop(i)
                        new_pos = pos[v]
                        # Adjust insertion index after pop
                        insert_at = (new_pos + 1) % (n) if new_pos < i else new_pos
                        tour.insert(insert_at, node)
                        for k in range(n): pos[tour[k]] = k
                        dlb[prev_u] = dlb[u_curr] = dlb[next_u] = dlb[v] = dlb[v_next] = False
                        improved = True
                        break
                
                if not improved: dlb[i] = True
            if time.time() - start_time > time_limit * 0.8: break
        return tour

    def double_bridge(tour):
        a, b, c = sorted(np.random.choice(range(1, n), 3, replace=False))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    best_tour = nearest_neighbor()
    pos = [0] * n
    for i, node in enumerate(best_tour): pos[node] = i
    best_tour = local_search(best_tour, pos)
    best_len = get_tour_length(best_tour)

    curr_tour, curr_len = list(best_tour), best_len
    temp = 0.05 * best_len / n
    
    while time.time() - start_time < time_limit * 0.92:
        perturbed = double_bridge(curr_tour)
        p_pos = [0] * n
        for i, node in enumerate(perturbed): p_pos[node] = i
        candidate_tour = local_search(perturbed, p_pos)
        candidate_len = get_tour_length(candidate_tour)
        
        if candidate_len < curr_len or np.random.random() < math.exp((curr_len - candidate_len) / temp):
            curr_tour, curr_len = candidate_tour, candidate_len
            if curr_len < best_len:
                best_tour, best_len = list(curr_tour), curr_len
        temp *= 0.995

    return best_tour
