import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))

    # Precompute neighbor list (top K nearest neighbors for each node)
    K = min(n - 1, 40)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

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
            next_node = min(unvisited, key=lambda x: dist_matrix[current, x])
            tour.append(next_node)
            unvisited.remove(next_node)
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
                
                i_next = (i + 1) % n
                v = tour[i_next]
                dist_uv = dist_matrix[u, v]
                
                found_for_u = False
                for w in neighbors[u]:
                    j = pos[w]
                    j_next = (j + 1) % n
                    x = tour[j_next]
                    
                    if x == u or v == w:
                        continue
                    
                    if dist_uv + dist_matrix[w, x] > dist_matrix[u, w] + dist_matrix[v, x]:
                        # Perform 2-opt swap
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            # Wrap around case
                            part = tour[i+1:] + tour[:j+1]
                            part = part[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                        
                        # Update positions for the reversed segment
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        improved = True
                        found_for_u = True
                        break # Move to next i
                
                if not found_for_u:
                    dlb[u] = True
            if time.time() - start_time > time_limit * 0.95:
                break
        return tour

    def double_bridge_kick(tour):
        if n < 8: return tour[1:] + tour[:1]
        a, b, c, d = sorted(np.random.choice(range(n), 4, replace=False))
        return tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]

    # Initial solution
    current_tour = nearest_neighbor()
    pos = [0] * n
    for i, node in enumerate(current_tour):
        pos[node] = i
    dlb = [False] * n
    current_tour = two_opt(current_tour, pos, dlb)
    current_len = get_tour_length(current_tour)
    
    best_tour = list(current_tour)
    best_len = current_len

    # ILS Loop
    while time.time() - start_time < time_limit * 0.85:
        # Kick
        new_tour = double_bridge_kick(current_tour)
        new_pos = [0] * n
        for i, node in enumerate(new_tour):
            new_pos[node] = i
        
        # Local Search
        new_dlb = [False] * n
        new_tour = two_opt(new_tour, new_pos, new_dlb)
        new_len = get_tour_length(new_tour)
        
        # Acceptance Criteria
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_tour = list(current_tour)
                best_len = current_len
        elif np.random.random() < 0.1: # Acceptance probability for exploration
            current_tour = new_tour
            current_len = new_len

    return best_tour
