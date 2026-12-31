import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=2))
    
    # Precompute k-nearest neighbors for each node
    k = min(n - 1, 30)
    knn = np.argsort(dist_matrix, axis=1)[:, 1:k+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            # Find nearest unvisited node
            dists = dist_matrix[current]
            best_node = -1
            min_dist = float('inf')
            for node in unvisited:
                if dists[node] < min_dist:
                    min_dist = dists[node]
                    best_node = node
            unvisited.remove(best_node)
            tour.append(best_node)
            current = best_node
        return tour

    def two_opt(tour, current_len):
        best_tour = np.array(tour)
        best_len = current_len
        pos = np.zeros(n, dtype=int)
        for i in range(n):
            pos[best_tour[i]] = i
            
        dlb = np.zeros(n, dtype=bool) # Don't Look Bits
        
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = best_tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = best_tour[u_next_idx]
                d_u_unext = dist_matrix[u, u_next]
                
                node_improved = False
                for v in knn[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = best_tour[v_next_idx]
                    
                    if v == u_next or v == u or v_next == u:
                        continue
                    
                    # 2-opt gain: (u, u_next), (v, v_next) -> (u, v), (u_next, v_next)
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - (d_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Perform 2-opt swap
                        if i < v_idx:
                            best_tour[i+1:v_idx+1] = best_tour[i+1:v_idx+1][::-1]
                        else:
                            # Wrap around
                            part = np.concatenate([best_tour[i+1:], best_tour[:v_idx+1]])[::-1]
                            split = n - (i + 1)
                            best_tour[i+1:] = part[:split]
                            best_tour[:v_idx+1] = part[split:]
                        
                        # Update positions and clear DLB for affected nodes
                        for idx in range(n):
                            node_at_idx = best_tour[idx]
                            pos[node_at_idx] = idx
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        best_len += delta
                        improved = True
                        node_improved = True
                        u_next = best_tour[u_next_idx]
                        d_u_unext = dist_matrix[u, u_next]
                
                if not node_improved:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.85:
                break
        return best_tour.tolist(), best_len

    def double_bridge_perturbation(tour):
        if n < 8: return tour[:]
        # Pick 4 random split points
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx
        # Reorder segments: (1, 4, 3, 2)
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = two_opt(current_tour, current_len)
    
    best_tour = current_tour[:]
    best_len = current_len

    # Iterated Local Search loop
    while time.time() - start_time < time_limit * 0.9:
        # Perturb
        perturbed_tour = double_bridge_perturbation(current_tour)
        perturbed_len = get_tour_length(perturbed_tour)
        
        # Local Search
        new_tour, new_len = two_opt(perturbed_tour, perturbed_len)
        
        # Acceptance Criterion
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_tour = current_tour[:]
                best_len = current_len
        elif random.random() < 0.02: # Small probability to escape plateaus
            current_tour = new_tour
            current_len = new_len

    return best_tour
