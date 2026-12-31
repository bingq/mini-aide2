import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate lists (nearest neighbors)
    k_neighbors = min(30, n - 1)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor(start_node):
        tour = [start_node]
        visited = [False] * n
        visited[start_node] = True
        curr = start_node
        for _ in range(n - 1):
            next_node = -1
            for neighbor in candidates[curr]:
                if not visited[neighbor]:
                    next_node = neighbor
                    break
            if next_node == -1:
                min_d = 1e18
                for j in range(n):
                    if not visited[j]:
                        d = dist_matrix[curr, j]
                        if d < min_d:
                            min_d = d
                            next_node = j
            tour.append(next_node)
            visited[next_node] = True
            curr = next_node
        return tour

    def two_opt(tour, current_len, pos, dlb, use_candidates=True):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > time_limit * 0.96:
                    return tour, current_len
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist_matrix[u, u_next]
                
                targets = candidates[u] if use_candidates else range(n)
                for v in targets:
                    j = pos[v]
                    v_next_idx = (j + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u or v == u_next or v_next == u:
                        continue
                    
                    d_old = d_u_unext + dist_matrix[v, v_next]
                    d_new = dist_matrix[u, v] + dist_matrix[u_next, v_next]
                    
                    if d_new < d_old - 1e-9:
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                            for k in range(i+1, j+1): pos[tour[k]] = k
                        else:
                            part = (tour[i+1:] + tour[:j+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                            for k in range(i+1, n): pos[tour[k]] = k
                            for k in range(0, j+1): pos[tour[k]] = k
                        
                        current_len += (d_new - d_old)
                        improved = True
                        node_improved = True
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        u_next = tour[u_next_idx]
                        d_u_unext = dist_matrix[u, u_next]

                if not node_improved:
                    dlb[u] = True
        return tour, current_len

    def double_bridge_kick(tour):
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:], idx

    # Multi-start initialization (Reduced to 2 starts to save time for ILS)
    best_tour = None
    best_len = 1e18
    for i in range(min(n, 2)):
        t = nearest_neighbor(random.randint(0, n-1))
        l = get_tour_length(t)
        p = [0] * n
        for idx, node in enumerate(t): p[node] = idx
        t, l = two_opt(t, l, p, [False] * n, use_candidates=False)
        if l < best_len:
            best_len = l
            best_tour = t

    current_tour, current_len = list(best_tour), best_len
    current_pos = [0] * n
    for idx, node in enumerate(current_tour): current_pos[node] = idx

    # Iterated Local Search
    while True:
        elapsed = time.time() - start_time
        if elapsed > time_limit * 0.92:
            break
            
        kicked_tour, kick_indices = double_bridge_kick(list(current_tour))
        kicked_len = get_tour_length(kicked_tour)
        kicked_pos = [0] * n
        for idx, node in enumerate(kicked_tour): kicked_pos[node] = idx
        
        # Reset DLB only for nodes near the kick points
        kicked_dlb = [True] * n
        for idx in kick_indices:
            for offset in range(-2, 3):
                kicked_dlb[kicked_tour[(idx + offset) % n]] = False
        
        new_tour, new_len = two_opt(kicked_tour, kicked_len, kicked_pos, kicked_dlb, use_candidates=True)
        
        if new_len < current_len:
            current_tour, current_len = new_tour, new_len
            if new_len < best_len:
                best_tour, best_len = list(new_tour), new_len
        else:
            # Simulated Annealing acceptance
            temp = (1.0 - (elapsed / (time_limit * 0.92))) * (best_len / n) * 0.04
            if temp > 1e-8 and random.random() < np.exp((current_len - new_len) / temp):
                current_tour, current_len = new_tour, new_len

    return best_tour
