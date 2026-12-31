import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))
    
    # Precompute neighbor list (top k nearest neighbors for each node)
    k_neighbors = min(n - 1, 25)
    neighbor_list = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = np.ones(n, dtype=bool)
        tour = np.zeros(n, dtype=int)
        unvisited[0] = False
        curr = 0
        for i in range(1, n):
            dists = dist_matrix[curr]
            # Mask visited nodes
            min_dist = np.inf
            next_node = -1
            for neighbor in range(n):
                if unvisited[neighbor] and dists[neighbor] < min_dist:
                    min_dist = dists[neighbor]
                    next_node = neighbor
            tour[i] = next_node
            unvisited[next_node] = False
            curr = next_node
        return tour.tolist()

    def fast_two_opt(tour, current_len, dlb):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                v_idx = (i + 1) % n
                v = tour[v_idx]
                dist_uv = dist_matrix[u, v]
                
                found_for_u = False
                for w in neighbor_list[u]:
                    dist_uw = dist_matrix[u, w]
                    if dist_uw >= dist_uv:
                        continue
                    
                    idx_w = pos[w]
                    idx_x = (idx_w + 1) % n
                    x = tour[idx_x]
                    
                    if x == u or w == v:
                        continue
                        
                    dist_vx = dist_matrix[v, x]
                    dist_wx = dist_matrix[w, x]
                    
                    delta = (dist_uw + dist_vx) - (dist_uv + dist_wx)
                    
                    if delta < -1e-9:
                        # Reverse segment
                        a, b = v_idx, idx_w
                        if a < b:
                            tour[a : b + 1] = tour[a : b + 1][::-1]
                        else:
                            segment = tour[a:] + tour[:b+1]
                            segment = segment[::-1]
                            split = n - a
                            tour[a:] = segment[:split]
                            tour[:b+1] = segment[split:]
                        
                        # Update positions and DLB
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        current_len += delta
                        improved = True
                        found_for_u = True
                        # Update v for the next neighbor check of u
                        v_idx = (i + 1) % n
                        v = tour[v_idx]
                        dist_uv = dist_matrix[u, v]

                if not found_for_u:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.9:
                break
        return tour, current_len

    def double_bridge_perturbation(tour):
        idx = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = idx[0], idx[1], idx[2]
        return tour[:i] + tour[k:] + tour[j:k] + tour[i:j]

    # Initial solution
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    dlb = [False] * n
    current_tour, current_len = fast_two_opt(current_tour, current_len, dlb)
    
    best_tour = list(current_tour)
    best_len = current_len
    
    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.85:
        perturbed_tour = double_bridge_perturbation(current_tour)
        perturbed_len = get_tour_length(perturbed_tour)
        
        # Reset DLB for nodes affected by perturbation
        dlb = [False] * n
        new_tour, new_len = fast_two_opt(perturbed_tour, perturbed_len, dlb)
        
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if new_len < best_len:
                best_tour = list(new_tour)
                best_len = new_len
        elif np.random.random() < 0.02: # Small acceptance for diversification
            current_tour = new_tour
            current_len = new_len

    return best_tour
