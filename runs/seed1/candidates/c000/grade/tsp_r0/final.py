import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))

    # Precompute candidate lists (nearest neighbors)
    k_neighbors = min(n - 1, 30)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_d, nxt = 1e18, -1
            for j in candidates[curr]:
                if not visited[j]:
                    d = dist_matrix[curr, j]
                    if d < best_d:
                        best_d, nxt = d, j
            if nxt == -1:
                for j in range(n):
                    if not visited[j]:
                        d = dist_matrix[curr, j]
                        if d < best_d:
                            best_d, nxt = d, j
            tour.append(nxt)
            visited[nxt] = True
        return tour

    def local_search(tour, end_time):
        improved = True
        dlb = [False] * n
        pos = [0] * n
        for idx, node in enumerate(tour):
            pos[node] = idx
        
        while improved:
            improved = False
            if time.time() > end_time:
                break
            
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                v_idx = (i + 1) % n
                v = tour[v_idx]
                dist_uv = dist_matrix[u, v]
                
                # 2-opt moves
                for w in candidates[u]:
                    p_w = pos[w]
                    p_z = (p_w + 1) % n
                    z = tour[p_z]
                    if w == u or w == v or z == u:
                        continue
                    
                    if dist_matrix[u, w] + dist_matrix[v, z] < dist_uv + dist_matrix[w, z]:
                        idx1, idx2 = (i + 1), p_w
                        if idx1 > idx2:
                            idx1, idx2 = p_z, i
                        
                        tour[idx1 : idx2 + 1] = tour[idx1 : idx2 + 1][::-1]
                        for k in range(idx1, idx2 + 1):
                            pos[tour[k]] = k
                        
                        dlb[u] = dlb[v] = dlb[w] = dlb[z] = False
                        node_improved = improved = True
                        v = tour[(i + 1) % n]
                        dist_uv = dist_matrix[u, v]

                # Or-opt (Relocate segments of length 1, 2, or 3)
                if not node_improved:
                    for length in [1, 2, 3]:
                        if node_improved or n <= length + 2: break
                        
                        # Segment starts at i, ends at i_end
                        i_end_idx = (i + length - 1) % n
                        if i + length > n: continue # Simplify: don't relocate wrap-around segments
                        
                        segment = tour[i : i + length]
                        u_prev = tour[(i - 1) % n]
                        u_next = tour[(i + length) % n]
                        
                        cost_remove = dist_matrix[u_prev, segment[0]] + dist_matrix[segment[-1], u_next] - dist_matrix[u_prev, u_next]
                        
                        # Try inserting after node 'a'
                        for w in candidates[segment[0]]:
                            p_a = pos[w]
                            p_b = (p_a + 1) % n
                            a, b = tour[p_a], tour[p_b]
                            
                            if a in segment or b in segment or a == u_prev:
                                continue
                                
                            cost_insert = dist_matrix[a, segment[0]] + dist_matrix[segment[-1], b] - dist_matrix[a, b]
                            if cost_insert < cost_remove - 1e-7:
                                # Perform relocation
                                for _ in range(length): tour.pop(i)
                                new_pos_a = pos[a]
                                insert_idx = (new_pos_a + 1) if new_pos_a < i else (new_pos_a + 1 - length)
                                tour[insert_idx:insert_idx] = segment
                                
                                for k in range(n): pos[tour[k]] = k
                                dlb[u_prev] = dlb[u_next] = dlb[a] = dlb[b] = False
                                node_improved = improved = True
                                break
                
                if not node_improved:
                    dlb[u] = True
        return tour

    def double_bridge(tour):
        p = sorted(random.sample(range(1, n), 3))
        a, b, c = p[0], p[1], p[2]
        return tour[:a] + tour[b:c] + tour[a:b] + tour[c:]

    # Initial construction
    current_tour = nearest_neighbor()
    current_tour = local_search(current_tour, start_time + time_limit * 0.4)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)

    # ILS Loop
    while time.time() - start_time < time_limit * 0.93:
        perturbed = double_bridge(current_tour)
        candidate = local_search(perturbed, start_time + time_limit * 0.97)
        candidate_len = get_tour_length(candidate)
        
        if candidate_len < best_len:
            best_tour = list(candidate)
            best_len = candidate_len
            current_tour = list(candidate)
        elif candidate_len < best_len * 1.03: # Tightened acceptance
            current_tour = list(candidate)
            
    return best_tour
