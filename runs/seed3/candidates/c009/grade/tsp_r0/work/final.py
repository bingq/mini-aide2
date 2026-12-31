import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate neighbors (top K nearest)
    K = min(n - 1, 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor(start_node=0):
        unvisited = np.ones(n, dtype=bool)
        tour = [start_node]
        unvisited[start_node] = False
        curr = start_node
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            masked_dists = np.where(unvisited, dists, np.inf)
            nxt = np.argmin(masked_dists)
            tour.append(nxt)
            unvisited[nxt] = False
            curr = nxt
        return tour

    def fast_2opt(tour, current_len):
        pos = [0] * n
        for idx, node in enumerate(tour):
            pos[node] = idx
        
        dlb = np.zeros(n, dtype=bool)
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                
                found_improvement = False
                for x in candidates[u]:
                    x_idx = pos[x]
                    y_idx = (x_idx + 1) % n
                    y = tour[y_idx]
                    
                    if x == v or y == u:
                        continue
                    
                    d_old = dist_matrix[u, v] + dist_matrix[x, y]
                    d_new = dist_matrix[u, x] + dist_matrix[v, y]
                    
                    if d_new < d_old - 1e-7:
                        a, b = u_next_idx, x_idx
                        if a < b:
                            tour[a:b+1] = tour[a:b+1][::-1]
                            for k in range(a, b+1): pos[tour[k]] = k
                        else:
                            part = (tour[a:] + tour[:b+1])[::-1]
                            split = n - a
                            tour[a:] = part[:split]
                            tour[:b+1] = part[split:]
                            for k in range(a, n): pos[tour[k]] = k
                            for k in range(0, b+1): pos[tour[k]] = k
                        
                        current_len -= (d_old - d_new)
                        dlb[u] = dlb[v] = dlb[x] = dlb[y] = False
                        v = tour[u_next_idx]
                        improved = True
                        found_improvement = True
                
                if not found_improvement:
                    dlb[u] = True
                
                if time.time() - start_time > time_limit * 0.95:
                    return tour, current_len
        return tour, current_len

    def double_bridge(tour):
        idx = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = idx[0], idx[1], idx[2]
        return tour[:i] + tour[k:] + tour[j:k] + tour[i:j]

    # Multi-start Nearest Neighbor
    best_init_tour = None
    best_init_len = float('inf')
    for start_node in range(0, min(n, 10)):
        t = nearest_neighbor(start_node)
        l = get_tour_length(t)
        if l < best_init_len:
            best_init_len = l
            best_init_tour = t

    current_tour, current_len = fast_2opt(best_init_tour, best_init_len)
    best_tour = list(current_tour)
    best_len = current_len

    # ILS Loop with Simulated Annealing acceptance
    temp = 0.05 * current_len / n
    cooling = 0.995
    
    while time.time() - start_time < time_limit * 0.92:
        p_tour = double_bridge(list(current_tour))
        p_len = get_tour_length(p_tour)
        new_tour, new_len = fast_2opt(p_tour, p_len)
        
        delta = new_len - current_len
        if delta < 0 or np.random.random() < np.exp(-delta / temp):
            current_tour = new_tour
            current_len = new_len
            if new_len < best_len:
                best_tour = list(new_tour)
                best_len = new_len
        
        temp *= cooling
        if temp < 1e-6:
            temp = 0.01 * best_len / n # Reheat slightly

    return best_tour
