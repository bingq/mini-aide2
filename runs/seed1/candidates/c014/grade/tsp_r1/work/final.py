import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))

    # Precompute candidate lists (nearest neighbors)
    k_neighbors = min(n - 1, 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors + 1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = list(range(1, n))
        tour = [0]
        curr = 0
        while unvisited:
            next_node = min(unvisited, key=lambda x: dist_matrix[curr, x])
            unvisited.remove(next_node)
            tour.append(next_node)
            curr = next_node
        return tour

    def two_opt(tour, pos, dl_bits):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dl_bits[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dist_matrix[u, v]
                
                found_improvement = False
                for neighbor in candidates[u]:
                    # Try 2-opt: replace (u, v) and (x, y) with (u, x) and (v, y)
                    # The segment to reverse is between v and x
                    x = neighbor
                    x_idx = pos[x]
                    y_idx = (x_idx + 1) % n
                    y = tour[y_idx]
                    
                    if x == v or y == u:
                        continue
                    
                    # New edges: (u, x) and (v, y)
                    if dist_matrix[u, x] + dist_matrix[v, y] < dist_uv + dist_matrix[x, y]:
                        # Perform 2-opt swap
                        # Reorder indices so i < j for slicing
                        idx1, idx2 = u_next_idx, x_idx
                        if idx1 <= idx2:
                            tour[idx1:idx2+1] = tour[idx1:idx2+1][::-1]
                        else:
                            # Wrap around case
                            part = (tour[idx1:] + tour[:idx2+1])[::-1]
                            split = n - idx1
                            tour[idx1:] = part[:split]
                            tour[:idx2+1] = part[split:]
                        
                        # Update positions
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        dl_bits[u] = dl_bits[v] = dl_bits[x] = dl_bits[y] = False
                        improved = True
                        found_improvement = True
                        break
                
                if not found_improvement:
                    dl_bits[u] = True
            
            if time.time() - start_time > time_limit * 0.85:
                break
        return tour

    def double_bridge_kick(tour):
        # Simple 4-opt kick
        size = n // 4
        if size < 1: return tour[:]
        a, b, c = sorted(np.random.choice(range(1, n-1), 3, replace=False))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    best_tour = nearest_neighbor()
    pos = [0] * n
    for i, node in enumerate(best_tour):
        pos[node] = i
    
    dl_bits = [False] * n
    best_tour = two_opt(best_tour, pos, dl_bits)
    best_len = get_tour_length(best_tour)

    # ILS Loop
    while time.time() - start_time < time_limit * 0.9:
        curr_tour = double_bridge_kick(best_tour)
        for i, node in enumerate(curr_tour):
            pos[node] = i
        dl_bits = [False] * n
        
        curr_tour = two_opt(curr_tour, pos, dl_bits)
        curr_len = get_tour_length(curr_tour)
        
        if curr_len < best_len:
            best_tour = curr_tour
            best_len = curr_len

    return best_tour
