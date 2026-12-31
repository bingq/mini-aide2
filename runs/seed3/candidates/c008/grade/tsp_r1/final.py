import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix and candidate lists
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))
    k_neighbors = min(n - 1, 30)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        start_node = random.randint(0, n - 1)
        tour = [start_node]
        unvisited = set(range(n))
        unvisited.remove(start_node)
        while unvisited:
            curr = tour[-1]
            best_next = -1
            for neighbor in candidates[curr]:
                if neighbor in unvisited:
                    best_next = neighbor
                    break
            if best_next == -1:
                best_next = min(unvisited, key=lambda x: dist_matrix[curr, x])
            tour.append(best_next)
            unvisited.remove(best_next)
        return tour

    def local_search(tour, end_time):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            if time.time() > end_time: break
            
            for i in range(n):
                a = tour[i]
                if dlb[a]: continue
                
                node_improved = False
                b_idx = (i + 1) % n
                b = tour[b_idx]
                d_ab = dist_matrix[a, b]
                
                # 2-opt moves
                for c in candidates[a]:
                    if c == a or c == b: continue
                    idx_c = pos[c]
                    idx_d = (idx_c + 1) % n
                    d = tour[idx_d]
                    if d == a or d == b: continue
                    
                    if d_ab + dist_matrix[c, d] > dist_matrix[a, c] + dist_matrix[b, d] + 1e-9:
                        if b_idx < idx_c:
                            tour[b_idx : idx_c + 1] = tour[b_idx : idx_c + 1][::-1]
                        else:
                            part = (tour[b_idx:] + tour[:idx_c + 1])[::-1]
                            split = n - b_idx
                            tour[b_idx:] = part[:split]
                            tour[:idx_c + 1] = part[split:]
                        for k in range(n): pos[tour[k]] = k
                        dlb[a] = dlb[b] = dlb[c] = dlb[d] = False
                        node_improved = improved = True
                        break
                
                if node_improved: continue

                # Or-opt 1 (Relocate single node a)
                prev_a = tour[(i - 1) % n]
                next_a = tour[(i + 1) % n]
                cost_removal = dist_matrix[prev_a, a] + dist_matrix[a, next_a] - dist_matrix[prev_a, next_a]
                for c in candidates[a]:
                    idx_c = pos[c]
                    idx_d = (idx_c + 1) % n
                    d = tour[idx_d]
                    if c == prev_a or d == a: continue
                    if dist_matrix[c, a] + dist_matrix[a, d] - dist_matrix[c, d] < cost_removal - 1e-9:
                        node = tour.pop(i)
                        new_idx = pos[c] + 1 if pos[c] < i else pos[c]
                        tour.insert(new_idx % n, node)
                        for k in range(n): pos[tour[k]] = k
                        dlb[prev_a] = dlb[next_a] = dlb[c] = dlb[d] = False
                        node_improved = improved = True
                        break
                
                if node_improved: continue
                
                # Or-opt 2 (Relocate two nodes a, b)
                next_b = tour[(b_idx + 1) % n]
                cost_removal2 = dist_matrix[prev_a, a] + dist_matrix[b, next_b] - dist_matrix[prev_a, next_b]
                for c in candidates[a]:
                    idx_c = pos[c]
                    idx_d = (idx_c + 1) % n
                    d = tour[idx_d]
                    if c == prev_a or d == a or c == b or d == b: continue
                    if dist_matrix[c, a] + dist_matrix[b, d] - dist_matrix[c, d] < cost_removal2 - 1e-9:
                        if i < b_idx:
                            nodes = [tour.pop(i), tour.pop(i)] # pop a then new i (which was b)
                        else: # wrap around case, simpler to skip or handle carefully
                            continue
                        
                        new_pos_c = pos[c]
                        if new_pos_c > i: new_pos_c -= 2
                        new_idx = (new_pos_c + 1) % len(tour)
                        tour.insert(new_idx, nodes[1])
                        tour.insert(new_idx, nodes[0])
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[prev_a] = dlb[next_b] = dlb[c] = dlb[d] = False
                        node_improved = improved = True
                        break

                if not node_improved:
                    dlb[a] = True
        return tour

    def double_bridge(tour):
        p = sorted(random.sample(range(n), 4))
        return tour[:p[0]] + tour[p[2]:p[3]] + tour[p[1]:p[2]] + tour[p[0]:p[1]] + tour[p[3]:]

    # Initial solution
    best_tour = nearest_neighbor()
    best_tour = local_search(best_tour, start_time + time_limit * 0.2)
    best_len = get_tour_length(best_tour)
    
    current_tour = list(best_tour)
    
    # ILS Loop
    while time.time() - start_time < time_limit * 0.93:
        kicked = double_bridge(list(current_tour))
        refined = local_search(kicked, start_time + time_limit * 0.97)
        refined_len = get_tour_length(refined)
        
        if refined_len < best_len - 1e-9:
            best_len = refined_len
            best_tour = list(refined)
            current_tour = list(refined)
        elif random.random() < 0.015: # Diversification
            current_tour = list(refined)
            
    return best_tour
