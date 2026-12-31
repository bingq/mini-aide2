import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))

    # Precompute nearest neighbors (candidate list)
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def two_opt(tour, dlb):
        pos = [0] * n
        for i, p in enumerate(tour):
            pos[p] = i
        
        improved_overall = False
        for _ in range(100): # Safety limit for iterations
            any_improvement = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                improved_u = False
                i_next = (i + 1) % n
                v = tour[i_next]
                dist_uv = dist_matrix[u, v]
                
                for w in neighbors[u]:
                    j = pos[w]
                    j_next = (j + 1) % n
                    z = tour[j_next]
                    
                    if v == w or u == z:
                        continue
                    
                    # Check 2-opt move: replace (u,v) and (w,z) with (u,w) and (v,z)
                    if dist_matrix[u, w] + dist_matrix[v, z] < dist_uv + dist_matrix[w, z]:
                        # Reverse segment between v and w
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            # Wrap around case
                            part = (tour[i+1:] + tour[:j+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                        
                        # Update positions
                        for idx in range(n):
                            pos[tour[idx]] = idx
                        
                        dlb[u] = dlb[v] = dlb[w] = dlb[z] = False
                        improved_u = True
                        any_improvement = True
                        improved_overall = True
                        # Re-fetch v and dist_uv after swap
                        v = tour[i_next]
                        dist_uv = dist_matrix[u, v]
                
                if not improved_u:
                    dlb[u] = True
            
            if not any_improvement:
                break
        return improved_overall

    def double_bridge_kick(tour):
        # Split tour into 4 segments and recombine
        n_t = len(tour)
        idx = sorted(random.sample(range(n_t), 4))
        a, b, c, d = idx
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial Greedy Solution
    current_node = 0
    unvisited = set(range(1, n))
    best_tour = [current_node]
    while unvisited:
        next_node = min(unvisited, key=lambda x: dist_matrix[current_node, x])
        unvisited.remove(next_node)
        best_tour.append(next_node)
        current_node = next_node
    
    dlb = [False] * n
    two_opt(best_tour, dlb)
    best_length = get_tour_length(best_tour)
    
    current_tour = list(best_tour)
    
    # ILS Loop
    while time.time() - start_time < time_limit * 0.92:
        # Perturbation
        kicked_tour = double_bridge_kick(current_tour)
        
        # Local Search
        dlb = [False] * n
        two_opt(kicked_tour, dlb)
        
        current_length = get_tour_length(kicked_tour)
        if current_length < best_length:
            best_length = current_length
            best_tour = list(kicked_tour)
            current_tour = list(kicked_tour)
        else:
            # Acceptance criterion: always return to best or small random chance
            if random.random() < 0.1:
                current_tour = list(kicked_tour)
            else:
                current_tour = list(best_tour)
                
    return best_tour
