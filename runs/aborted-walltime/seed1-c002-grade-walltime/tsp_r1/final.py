import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 4:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate neighbors (top K nearest)
    K = min(n - 1, 20)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1].tolist()

    def get_nn_tour(start_node):
        tour = [start_node]
        visited = [False] * n
        visited[start_node] = True
        curr = start_node
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            nearest = -1
            min_d = float('inf')
            for i in range(n):
                if not visited[i] and dists[i] < min_d:
                    min_d = dists[i]
                    nearest = i
            tour.append(nearest)
            visited[nearest] = True
            curr = nearest
        return tour

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def local_search(tour, deadline):
        best_tour = list(tour)
        dlb = [False] * n
        
        while time.time() < deadline:
            improved_any = False
            
            # 2-opt
            for i in range(n):
                if dlb[best_tour[i]]: continue
                
                improved_node = False
                u = best_tour[i]
                u_next_idx = (i + 1) % n
                u_next = best_tour[u_next_idx]
                d_u_unext = dist_matrix[u, u_next]
                
                # Pre-calculate positions for neighbor lookup
                pos = {node: idx for idx, node in enumerate(best_tour)}
                
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = best_tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    if d_u_unext + dist_matrix[v, v_next] > dist_matrix[u, v] + dist_matrix[u_next, v_next] + 1e-9:
                        # 2-opt swap
                        a, b = (i + 1), v_idx
                        if a < b:
                            best_tour[a:b+1] = best_tour[a:b+1][::-1]
                        else:
                            part = (best_tour[a:] + best_tour[:b+1])[::-1]
                            split = n - a
                            best_tour[a:] = part[:split]
                            best_tour[:b+1] = part[split:]
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved_node = True
                        improved_any = True
                        break
                
                if not improved_node:
                    # Or-opt (1, 2, 3 nodes)
                    for length in [1, 2, 3]:
                        # Segment to relocate starts at u_next
                        if u_next_idx + length <= n:
                            segment = best_tour[u_next_idx : u_next_idx + length]
                        else:
                            segment = best_tour[u_next_idx:] + best_tour[:(u_next_idx + length) % n]
                        
                        u_prev = u
                        u_last_next = best_tour[(u_next_idx + length) % n]
                        gain = dist_matrix[u_prev, segment[0]] + dist_matrix[segment[-1], u_last_next] - dist_matrix[u_prev, u_last_next]
                        
                        for v in neighbors[segment[0]]:
                            if v in segment: continue
                            v_idx = pos[v]
                            v_next = best_tour[(v_idx + 1) % n]
                            if v_next in segment: continue
                            
                            cost = dist_matrix[v, segment[0]] + dist_matrix[segment[-1], v_next] - dist_matrix[v, v_next]
                            if cost < gain - 1e-9:
                                # Relocate segment
                                new_tour = [node for node in best_tour if node not in segment]
                                for k in range(len(new_tour)):
                                    if new_tour[k] == v:
                                        best_tour = new_tour[:k+1] + segment + new_tour[k+1:]
                                        break
                                dlb[u_prev] = dlb[u_last_next] = dlb[v] = dlb[v_next] = False
                                improved_node = True
                                improved_any = True
                                break
                        if improved_node: break
                
                if not improved_node:
                    dlb[u] = True
            
            if not improved_any:
                break
        return best_tour

    def double_bridge(tour):
        if n < 8: return tour[1:] + tour[:1]
        p = sorted(random.sample(range(1, n), 3))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    # Initial solution
    current_tour = get_nn_tour(random.randint(0, n - 1))
    current_tour = local_search(current_tour, start_time + time_limit * 0.4)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)

    # Iterated Local Search
    deadline = start_time + time_limit * 0.95
    while time.time() < deadline:
        candidate = double_bridge(current_tour)
        candidate = local_search(candidate, deadline)
        candidate_len = get_tour_length(candidate)
        
        if candidate_len < best_len:
            best_len = candidate_len
            best_tour = list(candidate)
            current_tour = list(candidate)
        elif candidate_len < best_len * 1.02 and random.random() < 0.1:
            current_tour = list(candidate)

    return best_tour
