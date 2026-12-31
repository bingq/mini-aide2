import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))
    
    # Precompute candidate lists (nearest neighbors)
    k_neighbors = min(n - 1, 25)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(t):
        length = 0.0
        for i in range(n):
            length += dist_matrix[t[i], t[(i + 1) % n]]
        return length

    def get_nn_tour(start_node):
        tour = [start_node]
        unvisited = np.ones(n, dtype=bool)
        unvisited[start_node] = False
        curr = start_node
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            dists_masked = np.where(unvisited, dists, np.inf)
            next_node = np.argmin(dists_masked)
            tour.append(next_node)
            unvisited[next_node] = False
            curr = next_node
        return tour

    def fast_2opt(tour, pos, limit):
        improved = True
        dlb = [False] * n
        
        while improved:
            improved = False
            for i in range(n):
                if time.time() > limit:
                    return False
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                found_improvement = False
                for v in candidates[u]:
                    j = pos[v]
                    v_next_idx = (j + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v == tour[(i - 1) % n]:
                        continue
                    
                    if dist_matrix[u, v] + dist_matrix[u_next, v_next] < dist_u_unext + dist_matrix[v, v_next]:
                        # Always reverse the shorter segment to minimize work
                        # Segment A: (i+1) to j (length: (j - i + n) % n)
                        # Segment B: (j+1) to i (length: (i - j + n) % n)
                        len_a = (j - i + n) % n
                        if len_a <= n // 2:
                            idx1, idx2 = (i + 1) % n, j
                            if idx1 <= idx2:
                                tour[idx1:idx2+1] = tour[idx1:idx2+1][::-1]
                                for k in range(idx1, idx2 + 1):
                                    pos[tour[k]] = k
                            else:
                                part = (tour[idx1:] + tour[:idx2+1])[::-1]
                                split = n - idx1
                                tour[idx1:] = part[:split]
                                tour[:idx2+1] = part[split:]
                                for k in range(idx1, n): pos[tour[k]] = k
                                for k in range(0, idx2 + 1): pos[tour[k]] = k
                        else:
                            idx1, idx2 = (j + 1) % n, i
                            if idx1 <= idx2:
                                tour[idx1:idx2+1] = tour[idx1:idx2+1][::-1]
                                for k in range(idx1, idx2 + 1):
                                    pos[tour[k]] = k
                            else:
                                part = (tour[idx1:] + tour[:idx2+1])[::-1]
                                split = n - idx1
                                tour[idx1:] = part[:split]
                                tour[:idx2+1] = part[split:]
                                for k in range(idx1, n): pos[tour[k]] = k
                                for k in range(0, idx2 + 1): pos[tour[k]] = k
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        u_next = tour[u_next_idx]
                        dist_u_unext = dist_matrix[u, u_next]
                        improved = True
                        found_improvement = True
                
                if not found_improvement:
                    dlb[u] = True
        return True

    def double_bridge_kick(tour):
        size = len(tour)
        cuts = sorted(np.random.choice(range(1, size), 3, replace=False))
        a, b, c = cuts
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    best_tour = None
    best_len = float('inf')
    for start_node in range(0, n, max(1, n // 5)):
        curr_tour = get_nn_tour(start_node)
        curr_len = get_tour_length(curr_tour)
        if curr_len < best_len:
            best_len = curr_len
            best_tour = curr_tour

    pos = [0] * n
    for i, node in enumerate(best_tour):
        pos[node] = i
        
    fast_2opt(best_tour, pos, start_time + time_limit * 0.3)
    best_len = get_tour_length(best_tour)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        curr_tour = double_bridge_kick(best_tour[:])
        curr_pos = [0] * n
        for i, node in enumerate(curr_tour):
            curr_pos[node] = i
            
        fast_2opt(curr_tour, curr_pos, start_time + time_limit * 0.95)
        curr_len = get_tour_length(curr_tour)
        
        if curr_len < best_len:
            best_tour = curr_tour
            best_len = curr_len

    return best_tour
