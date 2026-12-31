import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))

    # Precompute nearest neighbors for pruning the search space
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def farthest_insertion():
        tour = [0]
        unvisited = list(range(1, n))
        # Find second node (farthest from 0)
        dists = dist_matrix[0]
        farthest_node = np.argmax(dists)
        tour.append(farthest_node)
        unvisited.remove(farthest_node)
        
        # Distances to the current tour
        min_dists = np.minimum(dist_matrix[0], dist_matrix[farthest_node])
        
        while unvisited:
            # Find node farthest from the tour
            farthest_idx = -1
            max_d = -1.0
            for i in unvisited:
                if min_dists[i] > max_d:
                    max_d = min_dists[i]
                    farthest_idx = i
            
            # Find best insertion place
            best_inc = float('inf')
            best_pos = -1
            u = farthest_idx
            for i in range(len(tour)):
                v, w = tour[i], tour[(i + 1) % len(tour)]
                inc = dist_matrix[v, u] + dist_matrix[u, w] - dist_matrix[v, w]
                if inc < best_inc:
                    best_inc = inc
                    best_pos = i + 1
            
            tour.insert(best_pos, u)
            unvisited.remove(u)
            min_dists = np.minimum(min_dists, dist_matrix[u])
        return tour

    def fast_two_opt(tour, length, tour_pos, dlb):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if dlb[i]: continue
                u = tour[i]
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                d_uv = dist_matrix[u, v]
                
                for w in neighbors[u]:
                    w_idx = tour_pos[w]
                    x_idx = (w_idx + 1) % n
                    x = tour[x_idx]
                    
                    if w == u or w == v or x == u: continue
                    
                    delta = dist_matrix[u, w] + dist_matrix[v, x] - (d_uv + dist_matrix[w, x])
                    if delta < -1e-7:
                        # Reverse segment between v and w
                        if i < w_idx:
                            tour[i+1:w_idx+1] = tour[i+1:w_idx+1][::-1]
                        else:
                            part = tour[i+1:] + tour[:w_idx+1]
                            part = part[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:w_idx+1] = part[split:]
                        
                        for idx in range(n): tour_pos[tour[idx]] = idx
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        length += delta
                        improved = True
                        break
                if not improved:
                    dlb[u] = True
            if time.time() - start_time > time_limit * 0.9: break
        return tour, length

    def double_bridge_kick(tour):
        idx = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = idx
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial construction
    current_tour = farthest_insertion()
    current_len = get_tour_length(current_tour)
    tour_pos = [0] * n
    for i, node in enumerate(current_tour): tour_pos[node] = i
    dlb = [False] * n
    
    # Initial Local Search
    current_tour, current_len = fast_two_opt(current_tour, current_len, tour_pos, dlb)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.85:
        kicked_tour = double_bridge_kick(best_tour)
        for i, node in enumerate(kicked_tour): tour_pos[node] = i
        kicked_len = get_tour_length(kicked_tour)
        dlb = [False] * n
        
        new_tour, new_len = fast_two_opt(kicked_tour, kicked_len, tour_pos, dlb)
        
        if new_len < best_len:
            best_tour = list(new_tour)
            best_len = new_len

    return best_tour
