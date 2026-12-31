import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :]) ** 2, axis=2))

    # Precompute candidate lists (nearest neighbors)
    # K=20-30 is usually optimal for N=300 in Python within 1s
    K = min(n - 1, 25)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = [True] * n
        tour = [0]
        unvisited[0] = False
        current = 0
        for _ in range(n - 1):
            next_node = -1
            # Check candidates first
            for neighbor in candidates[current]:
                if unvisited[neighbor]:
                    next_node = neighbor
                    break
            # If no candidate is unvisited, find the absolute nearest
            if next_node == -1:
                best_d = float('inf')
                for node in range(n):
                    if unvisited[node]:
                        d = dist_matrix[current, node]
                        if d < best_d:
                            best_d = d
                            next_node = node
            tour.append(next_node)
            unvisited[next_node] = False
            current = next_node
        return tour

    def fast_two_opt(tour, best_len, dlb):
        pos = [0] * n
        for i in range(n):
            pos[tour[i]] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                
                found_for_u = False
                for w in candidates[u]:
                    j = pos[w]
                    w_next_idx = (j + 1) % n
                    x = tour[w_next_idx]
                    
                    if w == v or x == u:
                        continue
                    
                    # 2-opt gain: (u,v) + (w,x) -> (u,w) + (v,x)
                    d_old = dist_matrix[u, v] + dist_matrix[w, x]
                    d_new = dist_matrix[u, w] + dist_matrix[v, x]
                    
                    if d_new < d_old - 1e-7:
                        # Reversal
                        idx_a, idx_b = u_next_idx, j
                        if idx_a < idx_b:
                            tour[idx_a : idx_b+1] = tour[idx_a : idx_b+1][::-1]
                        else:
                            # Wrap around reversal
                            num_to_reverse = (idx_b - idx_a + n) % n + 1
                            indices = [(idx_a + k) % n for k in range(num_to_reverse)]
                            nodes = [tour[idx] for idx in indices]
                            for k, idx in enumerate(indices):
                                tour[idx] = nodes[num_to_reverse - 1 - k]
                        
                        # Update positions for the reversed segment
                        num_to_reverse = (idx_b - idx_a + n) % n + 1
                        for k in range(num_to_reverse):
                            curr_idx = (idx_a + k) % n
                            pos[tour[curr_idx]] = curr_idx
                            
                        best_len += (d_new - d_old)
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        improved = True
                        found_for_u = True
                        v = tour[u_next_idx] 
                
                if not found_for_u:
                    dlb[u] = True
                
                if time.time() - start_time > time_limit * 0.95:
                    return tour, best_len
        return tour, best_len

    def double_bridge(tour):
        n_tour = len(tour)
        p = sorted(random.sample(range(n_tour), 4))
        a, b, c, d = p[0], p[1], p[2], p[3]
        new_tour = tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]
        # Nodes near the 4 break points
        affected = [tour[a-1], tour[a], tour[b-1], tour[b], tour[c-1], tour[c], tour[d-1], tour[d % n_tour]]
        return new_tour, affected

    # Initial Construction
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    
    # Initial Local Search
    dlb = [False] * n
    best_tour, best_len = fast_two_opt(current_tour, current_len, dlb)
    
    # ILS Loop
    temp = best_len * 0.005 / n
    while time.time() - start_time < time_limit * 0.92:
        perturbed_tour, affected = double_bridge(best_tour)
        
        dlb = [True] * n
        for node in affected:
            dlb[node] = False
            
        new_tour, new_len = fast_two_opt(perturbed_tour, get_tour_length(perturbed_tour), dlb)
        
        if new_len < best_len:
            best_len = new_len
            best_tour = new_tour
        else:
            # Metropolis-like acceptance
            if temp > 1e-9 and random.random() < np.exp((best_len - new_len) / temp):
                best_len = new_len
                best_tour = new_tour
        
        temp *= 0.995

    return [int(i) for i in best_tour]
