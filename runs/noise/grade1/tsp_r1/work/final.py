import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate sets (k nearest neighbors for each node)
    k_neighbors = min(n - 1, 40)
    candidate_set = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_nn_tour(start_node):
        tour = [start_node]
        visited = [False] * n
        visited[start_node] = True
        curr = start_node
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            next_node = -1
            min_dist = float('inf')
            for neighbor in range(n):
                if not visited[neighbor]:
                    if dists[neighbor] < min_dist:
                        min_dist = dists[neighbor]
                        next_node = neighbor
            tour.append(next_node)
            visited[next_node] = True
            curr = next_node
        return tour

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def local_search(tour, current_len):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > time_limit * 0.95:
                    return tour, current_len
                
                u = tour[i]
                if dlb[u]: continue
                
                v_idx = (i + 1) % n
                v = tour[v_idx]
                dist_uv = dist_matrix[u, v]
                
                found_improvement = False
                
                # 1. Try 2-opt moves using candidate set
                for w in candidate_set[u]:
                    idx_w = pos[w]
                    idx_x = (idx_w + 1) % n
                    x = tour[idx_x]
                    if x == u or x == v: continue
                    
                    delta = (dist_matrix[u, w] + dist_matrix[v, x]) - (dist_uv + dist_matrix[w, x])
                    if delta < -1e-9:
                        if v_idx < idx_w:
                            tour[v_idx : idx_w + 1] = tour[v_idx : idx_w + 1][::-1]
                            for k in range(v_idx, idx_w + 1): pos[tour[k]] = k
                        else:
                            part = (tour[v_idx:] + tour[:idx_w + 1])[::-1]
                            split = n - v_idx
                            tour[v_idx:] = part[:split]
                            tour[:idx_w + 1] = part[split:]
                            for k in range(v_idx, n): pos[tour[k]] = k
                            for k in range(0, idx_w + 1): pos[tour[k]] = k
                        
                        current_len += delta
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        found_improvement = True
                        break
                
                if found_improvement:
                    improved = True
                    continue

                # 2. Try Node Insertion (Relocate u)
                prev_u = tour[i - 1]
                next_u = tour[(i + 1) % n]
                cost_remove = dist_matrix[prev_u, next_u] - (dist_matrix[prev_u, u] + dist_matrix[u, next_u])
                
                for w in candidate_set[u]:
                    idx_w = pos[w]
                    idx_x = (idx_w + 1) % n
                    x = tour[idx_x]
                    if w == prev_u or w == u: continue
                    
                    cost_insert = (dist_matrix[w, u] + dist_matrix[u, x]) - dist_matrix[w, x]
                    if cost_remove + cost_insert < -1e-9:
                        val = tour.pop(i)
                        new_pos_w = pos[w]
                        insert_idx = (new_pos_w + 1) % n if new_pos_w < i else new_pos_w
                        tour.insert(insert_idx, val)
                        
                        low, high = min(i, insert_idx), max(i, insert_idx)
                        for k in range(low, high + 1): pos[tour[k]] = k
                        
                        current_len += (cost_remove + cost_insert)
                        dlb[prev_u] = dlb[u] = dlb[next_u] = dlb[w] = dlb[x] = False
                        found_improvement = True
                        break
                
                if found_improvement:
                    improved = True
                else:
                    dlb[u] = True
                    
        return tour, current_len

    def double_bridge(tour):
        p = sorted(random.sample(range(1, n), 3))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    # Initial solution
    best_tour = get_nn_tour(0)
    best_len = get_tour_length(best_tour)
    best_tour, best_len = local_search(best_tour, best_len)

    curr_tour, curr_len = list(best_tour), best_len
    
    # Simulated Annealing parameters
    temp = 0.01 * best_len / n
    cooling_rate = 0.995

    while time.time() - start_time < time_limit * 0.92:
        if random.random() < 0.05:
            temp_tour = get_nn_tour(random.randint(0, n - 1))
            temp_len = get_tour_length(temp_tour)
        else:
            temp_tour = double_bridge(curr_tour)
            temp_len = get_tour_length(temp_tour)
            
        temp_tour, temp_len = local_search(temp_tour, temp_len)
        
        if temp_len < best_len:
            best_len = temp_len
            best_tour = list(temp_tour)
            curr_tour, curr_len = list(temp_tour), temp_len
        else:
            # Metropolis-Hastings acceptance criterion
            delta = temp_len - curr_len
            if delta < 0 or (temp > 0 and random.random() < np.exp(-delta / temp)):
                curr_tour, curr_len = temp_tour, temp_len
        
        temp *= cooling_rate

    return best_tour
