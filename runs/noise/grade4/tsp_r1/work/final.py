import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))

    # Precompute candidate lists (top K nearest neighbors)
    K = min(n - 1, 25)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_d = 1e18
            nxt = -1
            for i in range(n):
                if not visited[i]:
                    d = dist_matrix[curr, i]
                    if d < best_d:
                        best_d = d
                        nxt = i
            tour.append(nxt)
            visited[nxt] = True
        return tour

    def local_search(tour, end_time):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() > end_time: return tour
                u1 = tour[i]
                if dlb[u1]: continue
                
                u2 = tour[(i + 1) % n]
                found_improvement = False
                
                # 1. Try 2-opt swaps using candidates
                for v1 in candidates[u1]:
                    v1_idx = pos[v1]
                    v2_idx = (v1_idx + 1) % n
                    v2 = tour[v2_idx]
                    if v1 == u2 or v2 == u1: continue
                    
                    gain = (dist_matrix[u1, u2] + dist_matrix[v1, v2]) - \
                           (dist_matrix[u1, v1] + dist_matrix[u2, v2])
                    
                    if gain > 1e-7:
                        # Reverse segment between u2 and v1
                        a, b = (i + 1), v1_idx
                        if a < b:
                            tour[a:b+1] = tour[a:b+1][::-1]
                        else: # Wrap around: reverse the other way
                            tour[a:] = tour[a:][::-1]
                            tour[:b+1] = tour[:b+1][::-1]
                            tour[:] = tour[::-1]
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[u1] = dlb[u2] = dlb[v1] = dlb[v2] = False
                        found_improvement = improved = True
                        break
                
                if found_improvement: continue

                # 2. Try Node Insertion (Or-opt 1)
                # Move u2 to be between v1 and v2
                for v1 in candidates[u2]:
                    v1_idx = pos[v1]
                    v2_idx = (v1_idx + 1) % n
                    v2 = tour[v2_idx]
                    if v1 == u1 or v1 == u2 or v2 == u2: continue
                    
                    u3 = tour[(i + 2) % n]
                    gain = (dist_matrix[u1, u2] + dist_matrix[u2, u3] + dist_matrix[v1, v2]) - \
                           (dist_matrix[u1, u3] + dist_matrix[v1, u2] + dist_matrix[u2, v2])
                    
                    if gain > 1e-7:
                        node_to_move = tour.pop((i + 1) % n)
                        new_pos = pos[v1]
                        # Adjust insertion index if pop happened before it
                        if (i + 1) % n < new_pos:
                            tour.insert(new_pos, node_to_move)
                        else:
                            tour.insert(new_pos + 1, node_to_move)
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[u1] = dlb[u2] = dlb[u3] = dlb[v1] = dlb[v2] = False
                        found_improvement = improved = True
                        break

                if not found_improvement:
                    dlb[u1] = True
        return tour

    def double_bridge(tour):
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    best_tour = nearest_neighbor()
    best_tour = local_search(best_tour, start_time + time_limit * 0.2)
    best_len = get_tour_length(best_tour)
    
    curr_tour = list(best_tour)
    cutoff = start_time + time_limit * 0.95
    
    while time.time() < cutoff:
        kicked = double_bridge(curr_tour)
        new_tour = local_search(kicked, time.time() + 0.05)
        new_len = get_tour_length(new_tour)
        
        if new_len < best_len - 1e-7:
            best_len = new_len
            best_tour = list(new_tour)
            curr_tour = list(new_tour)
        elif new_len < best_len * 1.02: # Acceptance threshold
            curr_tour = list(new_tour)
            
    return best_tour
