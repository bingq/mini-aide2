import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))
    
    # Precompute nearest neighbors for pruning (k=40 is efficient for n=300)
    k_neighbors = min(n - 1, 40)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_nn_tour(start_node):
        tour = [start_node]
        visited = np.zeros(n, dtype=bool)
        visited[start_node] = True
        curr = start_node
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            masked_dists = np.where(visited, np.inf, dists)
            next_node = np.argmin(masked_dists)
            tour.append(next_node)
            visited[next_node] = True
            curr = next_node
        return tour

    def optimize_2opt(tour, limit_time):
        best_tour = list(tour)
        pos = [0] * n
        for idx, node in enumerate(best_tour):
            pos[node] = idx
            
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > limit_time:
                    return best_tour
                
                u = best_tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                v_idx = (i + 1) % n
                v = best_tour[v_idx]
                dist_uv = dist_matrix[u, v]
                
                # Pruned search using precomputed neighbors
                for x in neighbors[u]:
                    x_idx = pos[x]
                    y_idx = (x_idx + 1) % n
                    y = best_tour[y_idx]
                    
                    if x == v or y == u:
                        continue
                    
                    # 2-opt move: replace (u,v) and (x,y) with (u,x) and (v,y)
                    if dist_matrix[u, x] + dist_matrix[v, y] < dist_uv + dist_matrix[x, y] - 1e-9:
                        a, b = i, x_idx
                        if a > b: a, b = b, a
                        
                        best_tour[a+1 : b+1] = best_tour[a+1 : b+1][::-1]
                        # Update position map for the reversed segment
                        for k in range(a + 1, b + 1):
                            pos[best_tour[k]] = k
                        
                        dlb[u] = dlb[v] = dlb[x] = dlb[y] = False
                        improved = True
                        node_improved = True
                        dist_uv = dist_matrix[u, best_tour[(i + 1) % n]]

                if not node_improved:
                    dlb[u] = True
        return best_tour

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def double_bridge_kick(tour):
        size = len(tour)
        a, b, c = sorted(np.random.choice(range(1, size-1), 3, replace=False))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Multi-start initialization: Try 3 different NN seeds to find a strong starting tour
    best_overall_tour = None
    best_overall_len = float('inf')
    
    seeds = [0, n // 3, 2 * n // 3]
    for seed in seeds:
        if time.time() - start_time > time_limit * 0.3:
            break
        current_tour = get_nn_tour(seed)
        current_tour = optimize_2opt(current_tour, time_limit * 0.4)
        current_len = get_tour_length(current_tour)
        if current_len < best_overall_len:
            best_overall_len = current_len
            best_overall_tour = current_tour
    
    # Iterated Local Search (ILS)
    while time.time() - start_time < time_limit * 0.95:
        # Perturb the best tour to escape local optima
        current_tour = double_bridge_kick(best_overall_tour)
        # Refine the perturbed tour with pruned 2-opt
        current_tour = optimize_2opt(current_tour, time_limit * 0.98)
        current_len = get_tour_length(current_tour)
        
        if current_len < best_overall_len:
            best_overall_len = current_len
            best_overall_tour = current_tour

    return best_overall_tour
