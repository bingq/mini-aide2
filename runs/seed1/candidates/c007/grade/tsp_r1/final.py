import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dists = np.linalg.norm(points[:, np.newaxis] - points[np.newaxis, :], axis=2)
    
    # Precompute nearest neighbors (top K) to speed up 2-opt
    K = min(n - 1, 20)
    neighbors = np.argsort(dists, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dists[tour[i], tour[(i + 1) % n]]
        return length

    def two_opt(tour, current_len):
        # Position lookup for nodes in the tour
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        improved = True
        dlb = [False] * n # Don't-look bits
        
        while improved:
            improved = False
            for i in range(n):
                if dlb[tour[i]]:
                    continue
                
                node_i = tour[i]
                node_next_i = tour[(i + 1) % n]
                d_i_next = dists[node_i, node_next_i]
                
                found_improvement = False
                # Only check nearest neighbors
                for node_j in neighbors[node_i]:
                    j = pos[node_j]
                    node_next_j = tour[(j + 1) % n]
                    
                    # 2-opt swap candidate: edges (i, i+1) and (j, j+1)
                    # New edges: (i, j) and (i+1, j+1)
                    if node_j == node_i or node_j == node_next_i or node_next_j == node_i:
                        continue
                        
                    d_new = dists[node_i, node_j] + dists[node_next_i, node_next_j]
                    d_curr = d_i_next + dists[node_j, node_next_j]
                    
                    if d_new < d_curr - 1e-9:
                        # Perform swap
                        idx1, idx2 = (i + 1) % n, j
                        if idx1 <= idx2:
                            tour[idx1:idx2+1] = tour[idx1:idx2+1][::-1]
                        else:
                            # Wrap around case
                            part = (tour[idx1:] + tour[:idx2+1])[::-1]
                            tour[idx1:] = part[:n-idx1]
                            tour[:idx2+1] = part[n-idx1:]
                        
                        # Update positions
                        for k in range(n):
                            pos[tour[k]] = k
                            
                        current_len -= (d_curr - d_new)
                        dlb[node_i] = dlb[node_next_i] = dlb[node_j] = dlb[node_next_j] = False
                        improved = True
                        found_improvement = True
                        break
                
                if not found_improvement:
                    dlb[node_i] = True
            
            if time.time() - start_time > time_limit * 0.9:
                break
        return tour, current_len

    def double_bridge_kick(tour):
        size = n // 4
        a, b, c = sorted(random.sample(range(1, n - 1), 3))
        # Four segments: [0..a-1], [a..b-1], [b..c-1], [c..n-1]
        # Reorder to: [0..a-1], [c..n-1], [b..c-1], [a..b-1]
        new_tour = tour[:a] + tour[c:] + tour[b:c] + tour[a:b]
        return new_tour

    # Initial solution: Nearest Neighbor
    current_node = 0
    unvisited = set(range(1, n))
    best_tour = [0]
    while unvisited:
        next_node = min(unvisited, key=lambda x: dists[current_node, x])
        unvisited.remove(next_node)
        best_tour.append(next_node)
        current_node = next_node
    
    current_len = get_tour_length(best_tour)
    best_tour, current_len = two_opt(best_tour, current_len)
    best_len = current_len

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.95:
        # Perturb
        new_tour = double_bridge_kick(best_tour[:])
        new_len = get_tour_length(new_tour)
        
        # Local Search
        new_tour, new_len = two_opt(new_tour, new_len)
        
        # Acceptance Criterion
        if new_len < best_len:
            best_tour = new_tour
            best_len = new_len
            
    return best_tour
