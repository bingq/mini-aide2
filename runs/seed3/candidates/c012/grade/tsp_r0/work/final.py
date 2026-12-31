import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))
    
    # Precompute candidate neighbors (top 20 nearest)
    candidate_size = min(20, n - 1)
    neighbors = [np.argsort(dist_matrix[i])[1:candidate_size+1].tolist() for i in range(n)]

    def get_tour_length(tour):
        length = 0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            dists = dist_matrix[current]
            best_d = float('inf')
            nxt = -1
            for node in unvisited:
                if dists[node] < best_d:
                    best_d = dists[node]
                    nxt = node
            tour.append(nxt)
            unvisited.remove(nxt)
            current = nxt
        return tour

    def opt_2(tour, current_len, pos):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                node_i = tour[i]
                if dlb[node_i]:
                    continue
                
                # We consider the edge (prev, i)
                prev_idx = (i - 1) % n
                node_prev = tour[prev_idx]
                d_prev_i = dist_matrix[node_prev, node_i]
                
                found_improvement = False
                for node_j in neighbors[node_prev]:
                    j = pos[node_j]
                    # The edge to replace (prev, i) and (j, next)
                    next_idx = (j + 1) % n
                    node_next = tour[next_idx]
                    
                    if node_j == node_prev or node_j == node_i or node_next == node_prev:
                        continue
                    
                    # 2-opt swap: (prev, i), (j, next) -> (prev, j), (i, next)
                    delta = (dist_matrix[node_prev, node_j] + dist_matrix[node_i, node_next] -
                             d_prev_i - dist_matrix[node_j, node_next])
                    
                    if delta < -1e-9:
                        # Reverse segment between i and j
                        if i <= j:
                            tour[i:j+1] = tour[i:j+1][::-1]
                            for k in range(i, j + 1):
                                pos[tour[k]] = k
                        else:
                            # Wrap around: reverse [i...n-1] and [0...j]
                            part = (tour[i:] + tour[:j+1])[::-1]
                            split = n - i
                            tour[i:] = part[:split]
                            tour[:j+1] = part[split:]
                            for k in range(i, n): pos[tour[k]] = k
                            for k in range(0, j + 1): pos[tour[k]] = k
                        
                        current_len += delta
                        improved = True
                        found_improvement = True
                        dlb[node_prev] = dlb[node_i] = dlb[node_j] = dlb[node_next] = False
                        break
                
                if not found_improvement:
                    dlb[node_i] = True
            
            if time.time() - start_time > time_limit * 0.85:
                break
        return tour, current_len

    def double_bridge_kick(tour):
        if n < 8: return tour[::-1]
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = p
        # Standard 4-opt double bridge
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    current_tour = nearest_neighbor()
    pos = [0] * n
    for i, node in enumerate(current_tour):
        pos[node] = i
    current_len = get_tour_length(current_tour)
    current_tour, current_len = opt_2(current_tour, current_len, pos)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.93:
        kicked_tour = double_bridge_kick(list(current_tour))
        for i, node in enumerate(kicked_tour):
            pos[node] = i
        kicked_len = get_tour_length(kicked_tour)
        
        new_tour, new_len = opt_2(kicked_tour, kicked_len, pos)
        
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_tour = list(current_tour)
                best_len = current_len
        elif np.random.random() < 0.01: # Acceptance for exploration
            current_tour = new_tour
            current_len = new_len

    return best_tour
