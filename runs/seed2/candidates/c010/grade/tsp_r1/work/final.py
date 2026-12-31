import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))
    
    # Precompute neighbor lists (top K nearest neighbors for each node)
    K = min(n - 1, 30)
    neighbor_list = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_dist = 1e18
            next_node = -1
            for i in range(n):
                if not visited[i]:
                    d = dist_matrix[curr, i]
                    if d < best_dist:
                        best_dist = d
                        next_node = i
            tour.append(next_node)
            visited[next_node] = True
        return tour

    def fast_2opt(tour, current_len, dlb, tour_pos):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dist_matrix[u, v]
                
                for w in neighbor_list[u]:
                    dist_uw = dist_matrix[u, w]
                    if dist_uw >= dist_uv:
                        continue
                    
                    idx_w = tour_pos[w]
                    idx_z = (idx_w + 1) % n
                    z = tour[idx_z]
                    
                    if z == u or w == v:
                        continue

                    delta = (dist_uw + dist_matrix[v, z]) - (dist_uv + dist_matrix[w, z])
                    
                    if delta < -1e-9:
                        # Perform 2-opt swap: reverse segment between v and w
                        a, b = u_next_idx, idx_w
                        if a <= b:
                            # Reverse tour[a:b+1]
                            tour[a:b+1] = tour[a:b+1][::-1]
                            for k in range(a, b + 1):
                                tour_pos[tour[k]] = k
                        else:
                            # Wraps around: reverse tour[a:] + tour[:b+1]
                            segment = tour[a:] + tour[:b+1]
                            segment = segment[::-1]
                            split = n - a
                            tour[a:] = segment[:split]
                            tour[:b+1] = segment[split:]
                            for k in range(a, n):
                                tour_pos[tour[k]] = k
                            for k in range(0, b + 1):
                                tour_pos[tour[k]] = k
                            
                        current_len += delta
                        dlb[u] = dlb[v] = dlb[w] = dlb[z] = False
                        node_improved = True
                        improved = True
                        v = tour[u_next_idx]
                        dist_uv = dist_matrix[u, v]

                if not node_improved:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.85:
                break
        return tour, current_len

    def double_bridge_kick(tour):
        n_t = len(tour)
        pos = sorted(random.sample(range(n_t), 4))
        p1, p2, p3, p4 = pos
        new_tour = tour[:p1] + tour[p3:p4] + tour[p2:p3] + tour[p1:p2] + tour[p4:]
        affected = {tour[p1-1], tour[p1], tour[p2-1], tour[p2], tour[p3-1], tour[p3], tour[p4-1], tour[p4 % n_t]}
        return new_tour, affected

    # Initial Solution
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    tour_pos = [0] * n
    for i in range(n):
        tour_pos[current_tour[i]] = i
        
    dlb = [False] * n
    current_tour, current_len = fast_2opt(current_tour, current_len, dlb, tour_pos)
    
    best_tour = list(current_tour)
    best_len = current_len
    
    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.94:
        kicked_tour, affected_nodes = double_bridge_kick(current_tour)
        kicked_len = get_tour_length(kicked_tour)
        
        for i in range(n):
            tour_pos[kicked_tour[i]] = i
        for node in affected_nodes:
            dlb[node] = False
        
        new_tour, new_len = fast_2opt(kicked_tour, kicked_len, dlb, tour_pos)
        
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_tour = list(current_tour)
                best_len = current_len
        else:
            # Simple threshold acceptance to allow some uphill moves
            if random.random() < 0.02:
                current_tour = new_tour
                current_len = new_len

    return best_tour
