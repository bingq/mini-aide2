import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))

    # Precompute neighbor list (nearest 25 neighbors)
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors + 1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    # Initial tour: Nearest Neighbor
    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            next_node = min(unvisited, key=lambda x: dist_matrix[current, x])
            tour.append(next_node)
            unvisited.remove(next_node)
            current = next_node
        return tour

    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Don't Look Bits
    dlb = [False] * n

    def local_search_2opt(tour, tour_len):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if dlb[tour[i]]:
                    continue
                
                node_i = tour[i]
                node_i_next = tour[(i + 1) % n]
                dist_i_next = dist_matrix[node_i, node_i_next]
                
                found_for_i = False
                # Check neighbors for potential 2-opt moves
                for node_j in neighbors[node_i]:
                    # Find position of node_j in tour
                    # This is slow, but we can optimize by keeping an index array
                    j = pos[node_j]
                    if j == i or j == (i + 1) % n or j == (i - 1) % n:
                        continue
                    
                    node_j_next = tour[(j + 1) % n]
                    
                    # Current edges: (i, i+1) and (j, j+1)
                    # New edges: (i, j) and (i+1, j+1)
                    delta = (dist_matrix[node_i, node_j] + dist_matrix[node_i_next, node_j_next] -
                             dist_i_next - dist_matrix[node_j, node_j_next])
                    
                    if delta < -1e-9:
                        # Perform 2-opt swap
                        if i < j:
                            tour[i+1:j+1] = reversed(tour[i+1:j+1])
                        else:
                            # Wrap around case
                            part = tour[i+1:] + tour[:j+1]
                            part.reverse()
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                        
                        # Update positions
                        for k in range(n): pos[tour[k]] = k
                        
                        tour_len += delta
                        dlb[node_i] = dlb[node_i_next] = dlb[node_j] = dlb[node_j_next] = False
                        improved = True
                        found_for_i = True
                        break
                
                if not found_for_i:
                    dlb[node_i] = True
        return tour_len

    def double_bridge_kick(tour):
        # 4-opt kick: split tour into 4 segments and reconnect as A-D-C-B
        size = n // 4
        a = random.randint(1, size)
        b = a + random.randint(1, size)
        c = b + random.randint(1, size)
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    pos = [0] * n
    for k in range(n): pos[current_tour[k]] = k
    
    current_len = local_search_2opt(current_tour, current_len)
    best_tour, best_len = list(current_tour), current_len

    # Main ILS loop
    iteration = 0
    while time.time() - start_time < time_limit - 0.05:
        # Kick
        new_tour = double_bridge_kick(current_tour)
        for k in range(n): pos[new_tour[k]] = k
        new_len = get_tour_length(new_tour)
        
        # Reset DLB for nodes affected by kick
        dlb = [False] * n
        
        # Local Search
        new_len = local_search_2opt(new_tour, new_len)
        
        # Acceptance Criterion (Simple Hill Climbing / Better only)
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_len = current_len
                best_tour = list(current_tour)
        elif random.random() < 0.01: # Small probability to accept worse to escape
            current_tour = new_tour
            current_len = new_len
            
        iteration += 1

    return best_tour
