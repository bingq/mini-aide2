import numpy as np
import time
import random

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
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1].tolist()

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor(start_node=0):
        visited = [False] * n
        tour = [start_node]
        visited[start_node] = True
        curr = start_node
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            best_dist = float('inf')
            next_node = -1
            for i in range(n):
                if not visited[i] and dists[i] < best_dist:
                    best_dist = dists[i]
                    next_node = i
            tour.append(next_node)
            visited[next_node] = True
            curr = next_node
        return tour

    def fast_2opt(tour, end_time):
        pos = [0] * n
        for idx, node in enumerate(tour):
            pos[node] = idx
        
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                if time.time() > end_time:
                    return tour
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                idx_v = (i + 1) % n
                v = tour[idx_v]
                dist_uv = dist_matrix[u, v]

                for w in candidates[u]:
                    idx_w = pos[w]
                    idx_z = (idx_w + 1) % n
                    z = tour[idx_z]
                    
                    if w == v or z == u:
                        continue
                    
                    # Check if 2-opt swap (u,v), (w,z) -> (u,w), (v,z) is beneficial
                    if dist_matrix[u, w] + dist_matrix[v, z] < dist_uv + dist_matrix[w, z]:
                        if i < idx_w:
                            tour[i+1:idx_w+1] = tour[i+1:idx_w+1][::-1]
                            for k in range(i+1, idx_w+1):
                                pos[tour[k]] = k
                        else:
                            tour[idx_w+1:i+1] = tour[idx_w+1:i+1][::-1]
                            for k in range(idx_w+1, i+1):
                                pos[tour[k]] = k
                            
                        dlb[u] = dlb[v] = dlb[w] = dlb[z] = False
                        node_improved = True
                        improved = True
                        v = tour[idx_v]
                        dist_uv = dist_matrix[u, v]
                
                if not node_improved:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        if n < 8:
            res = list(tour)
            random.shuffle(res)
            return res
        a, b, c, d = sorted(random.sample(range(n), 4))
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    best_tour = nearest_neighbor(random.randint(0, n - 1))
    best_tour = fast_2opt(best_tour, start_time + time_limit * 0.2)
    best_len = get_tour_length(best_tour)
    
    current_tour = list(best_tour)
    current_len = best_len

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.94:
        kicked_tour = double_bridge_kick(current_tour)
        # Use a slightly longer time slice for the refinement to allow deeper search
        refined_tour = fast_2opt(kicked_tour, time.time() + 0.06)
        refined_len = get_tour_length(refined_tour)
        
        if refined_len < current_len:
            current_tour = list(refined_tour)
            current_len = refined_len
            if refined_len < best_len:
                best_len = refined_len
                best_tour = list(refined_tour)
        elif random.random() < 0.015: # Slightly reduced probabilistic acceptance
            current_tour = list(refined_tour)
            current_len = refined_len
        else:
            current_tour = list(best_tour)
            current_len = best_len

    return best_tour
