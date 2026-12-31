import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :]) ** 2, axis=2))

    # Precompute neighbor lists (top K nearest neighbors)
    K = min(n - 1, 20)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_nn_tour(start_node):
        visited = [False] * n
        tour = [0] * n
        tour[0] = start_node
        visited[start_node] = True
        curr = start_node
        for i in range(1, n):
            best_d = float('inf')
            next_node = -1
            for neighbor in neighbors[curr]:
                if not visited[neighbor]:
                    next_node = neighbor
                    break
            if next_node == -1:
                for j in range(n):
                    if not visited[j]:
                        d = dist_matrix[curr, j]
                        if d < best_d:
                            best_d = d
                            next_node = j
            tour[i] = next_node
            visited[next_node] = True
            curr = next_node
        return tour

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def local_search_2opt(tour, pos):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                v_idx = (i + 1) % n
                v = tour[v_idx]
                dist_uv = dist_matrix[u, v]
                
                for w in neighbors[u]:
                    dist_uw = dist_matrix[u, w]
                    if dist_uw >= dist_uv:
                        continue
                    
                    j = pos[w]
                    z_idx = (j + 1) % n
                    z = tour[z_idx]
                    
                    if dist_uv + dist_matrix[w, z] > dist_uw + dist_matrix[v, z]:
                        # 2-opt swap
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            part = tour[i+1:] + tour[:j+1]
                            part = part[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                        
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        v = tour[v_idx]
                        dist_uv = dist_matrix[u, v]
                        improved = True
            if time.time() - start_time > time_limit - 0.05:
                break
        return tour

    def double_bridge_kick(tour):
        # Split tour into 4 segments and reconnect them
        size = n // 4
        a, b, c = sorted(np.random.choice(range(1, n-1), 3, replace=False))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    current_tour = get_nn_tour(0)
    pos = [0] * n
    for i, node in enumerate(current_tour):
        pos[node] = i
    
    current_tour = local_search_2opt(current_tour, pos)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)

    # Iterated Local Search
    while time.time() - start_time < time_limit - 0.1:
        # Kick
        kicked_tour = double_bridge_kick(best_tour)
        kicked_pos = [0] * n
        for i, node in enumerate(kicked_tour):
            kicked_pos[node] = i
        
        # Local Search
        new_tour = local_search_2opt(kicked_tour, kicked_pos)
        new_len = get_tour_length(new_tour)
        
        if new_len < best_len:
            best_len = new_len
            best_tour = list(new_tour)
            
    return best_tour
