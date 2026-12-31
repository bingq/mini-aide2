import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=2))

    # Precompute nearest neighbors (candidate list)
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        curr = random.randint(0, n - 1)
        tour = [curr]
        unvisited = set(range(n))
        unvisited.remove(curr)
        while unvisited:
            best_d = float('inf')
            best_v = -1
            for v in unvisited:
                d = dist_matrix[curr, v]
                if d < best_d:
                    best_d = d
                    best_v = v
            curr = best_v
            tour.append(curr)
            unvisited.remove(curr)
        return tour

    def local_search(tour, start_t, limit):
        pos = [0] * n
        for idx, node in enumerate(tour):
            pos[node] = idx
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_t > limit: return tour
                u = tour[i]
                if dlb[u]: continue
                
                found_better = False
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist_matrix[u, u_next]

                # 2-opt moves
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    if v == u_next or v_next == u: continue
                    
                    if dist_matrix[u, v] + dist_matrix[u_next, v_next] < d_u_unext + dist_matrix[v, v_next]:
                        if i < v_idx:
                            tour[i+1:v_idx+1] = tour[i+1:v_idx+1][::-1]
                        else:
                            part = (tour[i+1:] + tour[:v_idx+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:], tour[:v_idx+1] = part[:split], part[split:]
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_better = improved = True
                        break
                
                if found_better: continue

                # Or-opt (Length 1 and 2 Re-insertion)
                for length in [1, 2]:
                    idx_s = i
                    idx_e = (i + length - 1) % n
                    u_prev = tour[(idx_s - 1 + n) % n]
                    u_start = tour[idx_s]
                    u_end = tour[idx_e]
                    u_post = tour[(idx_e + 1) % n]
                    
                    removal_gain = dist_matrix[u_prev, u_start] + dist_matrix[u_end, u_post] - dist_matrix[u_prev, u_post]
                    if removal_gain > 1e-9:
                        for v in neighbors[u_start]:
                            v_idx = pos[v]
                            # Check if v is part of the segment
                            is_in_segment = False
                            for step in range(length):
                                if tour[(idx_s + step) % n] == v:
                                    is_in_segment = True
                                    break
                            if is_in_segment or v == u_prev: continue
                            
                            v_next_idx = (v_idx + 1) % n
                            v_next = tour[v_next_idx]
                            insertion_cost = dist_matrix[v, u_start] + dist_matrix[u_end, v_next] - dist_matrix[v, v_next]
                            
                            if removal_gain > insertion_cost + 1e-9:
                                if idx_s <= idx_e:
                                    segment = tour[idx_s:idx_e+1]
                                    del tour[idx_s:idx_e+1]
                                else:
                                    segment = tour[idx_s:] + tour[:idx_e+1]
                                    del tour[idx_s:]
                                    del tour[:idx_e+1]
                                
                                for k in range(len(tour)): pos[tour[k]] = k
                                new_v_idx = pos[v]
                                insert_at = new_v_idx + 1
                                tour[insert_at:insert_at] = segment
                                
                                for k in range(n): pos[tour[k]] = k
                                dlb[u_prev] = dlb[u_post] = dlb[v] = dlb[v_next] = False
                                for node in segment: dlb[node] = False
                                found_better = improved = True
                                break
                        if found_better: break

                if not found_better: dlb[u] = True
        return tour

    def double_bridge(tour):
        p = sorted(random.sample(range(n), 4))
        return tour[:p[0]] + tour[p[2]:p[3]] + tour[p[1]:p[2]] + tour[p[0]:p[1]] + tour[p[3]:]

    current_tour = nearest_neighbor()
    current_tour = local_search(current_tour, start_time, time_limit * 0.3)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)
    
    while time.time() - start_time < time_limit * 0.94:
        kicked = double_bridge(current_tour)
        candidate = local_search(kicked, start_time, time_limit * 0.97)
        cand_len = get_tour_length(candidate)
        
        if cand_len < best_len:
            best_tour, best_len = list(candidate), cand_len
            current_tour = list(candidate)
        elif cand_len < best_len * 1.005:
            current_tour = list(candidate)
            
    return best_tour
