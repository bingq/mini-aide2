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

    # Precompute candidate lists (nearest neighbors)
    candidate_size = min(20, n - 1)
    candidate_lists = np.argsort(dist_matrix, axis=1)[:, 1:candidate_size + 1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    # Initial tour: Nearest Neighbor
    def nearest_neighbor_tour(start_node):
        visited = [False] * n
        tour = [start_node]
        visited[start_node] = True
        current = start_node
        for _ in range(n - 1):
            next_node = -1
            min_dist = float('inf')
            for neighbor in range(n):
                if not visited[neighbor]:
                    d = dist_matrix[current, neighbor]
                    if d < min_dist:
                        min_dist = d
                        next_node = neighbor
            tour.append(next_node)
            visited[next_node] = True
            current = next_node
        return tour

    def two_opt(tour, pos, dlb):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                improved_u = False
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]

                for v in candidate_lists[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]

                    if v == u_next or v_next == u:
                        continue

                    # Current edges: (u, u_next) and (v, v_next)
                    # New edges: (u, v) and (u_next, v_next)
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_u_unext + dist_matrix[v, v_next])

                    if delta < -1e-9:
                        # Reverse segment between u_next and v
                        start_change, end_change = u_next_idx, v_idx
                        if start_change > end_change:
                            # Handle wrap around
                            segment_len = (end_change - start_change + n) % n + 1
                        else:
                            segment_len = end_change - start_change + 1
                        
                        # Standard 2-opt swap (reverse segment)
                        l, r = u_next_idx, v_idx
                        num_swaps = ((v_idx - u_next_idx + n) % n + 1) // 2
                        for _ in range(num_swaps):
                            tour[l], tour[r] = tour[r], tour[l]
                            pos[tour[l]], pos[tour[r]] = l, r
                            l = (l + 1) % n
                            r = (r - 1 + n) % n
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved_u = True
                        improved = True
                        # Re-fetch u_next after swap
                        u_next_idx = (i + 1) % n
                        u_next = tour[u_next_idx]
                        dist_u_unext = dist_matrix[u, u_next]

                if not improved_u:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour, pos):
        # Split tour into 4 segments and reconnect them
        # A-B-C-D -> A-D-C-B
        indices = sorted(random.sample(range(n), 4))
        a, b, c, d = indices
        # Segments: [a+1, b], [b+1, c], [c+1, d], [d+1, a]
        seg1 = tour[a+1:b+1]
        seg2 = tour[b+1:c+1]
        seg3 = tour[c+1:d+1]
        seg4 = tour[d+1:] + tour[:a+1]
        
        new_tour = seg1 + seg3 + seg2 + seg4
        for i in range(n):
            pos[new_tour[i]] = i
        return new_tour

    # ILS Main Loop
    best_tour = nearest_neighbor_tour(0)
    pos = [0] * n
    for i in range(n):
        pos[best_tour[i]] = i
    dlb = [False] * n
    
    best_tour = two_opt(best_tour, pos, dlb)
    best_length = get_tour_length(best_tour)
    
    current_tour = list(best_tour)
    current_length = best_length

    iteration = 0
    # Time management: leave a small buffer
    while time.time() - start_time < time_limit - 0.05:
        # Perturbation
        kicked_tour = double_bridge_kick(list(current_tour), pos)
        dlb = [False] * n
        
        # Local Search
        candidate_tour = two_opt(kicked_tour, pos, dlb)
        candidate_length = get_tour_length(candidate_tour)
        
        # Acceptance Criterion (Accept if better or with a small probability/threshold)
        if candidate_length < current_length:
            current_tour = list(candidate_tour)
            current_length = candidate_length
            if candidate_length < best_length:
                best_tour = list(candidate_tour)
                best_length = candidate_length
        elif random.random() < 0.01: # Small escape probability
            current_tour = list(candidate_tour)
            current_length = candidate_length
            
        iteration += 1

    return best_tour
