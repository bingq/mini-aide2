import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate lists (top k nearest neighbors)
    k_neighbors = min(n - 1, 20)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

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
            next_node = -1
            for neighbor in candidates[curr]:
                if not visited[neighbor]:
                    next_node = neighbor
                    break
            if next_node == -1:
                best_d = 1e18
                for j in range(n):
                    if not visited[j]:
                        d = dist_matrix[curr, j]
                        if d < best_d:
                            best_d = d
                            next_node = j
            tour.append(next_node)
            visited[next_node] = True
        return tour

    def local_search(tour, tour_len):
        dlb = [False] * n
        pos = [0] * n
        for idx, node in enumerate(tour):
            pos[node] = idx
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                a = tour[i]
                if dlb[a]: continue
                
                node_improved = False
                # 2-opt moves
                b_idx = (i + 1) % n
                b = tour[b_idx]
                dist_ab = dist_matrix[a, b]
                
                for c in candidates[a]:
                    c_idx = pos[c]
                    d_idx = (c_idx + 1) % n
                    d = tour[d_idx]
                    if c == b or d == a: continue
                    
                    gain = (dist_ab + dist_matrix[c, d]) - (dist_matrix[a, c] + dist_matrix[b, d])
                    if gain > 1e-9:
                        if i < c_idx:
                            tour[i+1:c_idx+1] = tour[i+1:c_idx+1][::-1]
                            for idx in range(i+1, c_idx+1): pos[tour[idx]] = idx
                        else:
                            part = (tour[i+1:] + tour[:c_idx+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:c_idx+1] = part[split:]
                            for idx in range(i+1, n): pos[tour[idx]] = idx
                            for idx in range(0, c_idx+1): pos[tour[idx]] = idx
                        
                        tour_len -= gain
                        node_improved = True
                        dlb[a] = dlb[b] = dlb[c] = dlb[d] = False
                        break

                # Or-opt (length 1)
                if not node_improved:
                    prev_a = tour[(i - 1) % n]
                    next_a = tour[(i + 1) % n]
                    dist_base = dist_matrix[prev_a, a] + dist_matrix[a, next_a]
                    for v in candidates[a]:
                        v_idx = pos[v]
                        w_idx = (v_idx + 1) % n
                        w = tour[w_idx]
                        if v == prev_a or v == a: continue
                        
                        gain = (dist_base + dist_matrix[v, w]) - \
                               (dist_matrix[prev_a, next_a] + dist_matrix[v, a] + dist_matrix[a, w])
                        if gain > 1e-9:
                            node = tour.pop(i)
                            new_v_idx = pos[v]
                            # Adjust insertion index if pop shifted the target
                            insert_at = (new_v_idx + 1) % n if new_v_idx < i else new_v_idx
                            tour.insert(insert_at, node)
                            # Partial pos update is complex for pop/insert, full update is safer
                            for idx in range(n): pos[tour[idx]] = idx
                            tour_len -= gain
                            node_improved = True
                            dlb[prev_a] = dlb[a] = dlb[next_a] = dlb[v] = dlb[w] = False
                            break
                
                if node_improved: improved = True
                else: dlb[a] = True
                if time.time() - start_time > time_limit * 0.95: return tour, tour_len
        return tour, tour_len

    def double_bridge_kick(tour):
        p = sorted(random.sample(range(1, n), 3))
        i, j, k = p[0], p[1], p[2]
        return tour[:i] + tour[k:] + tour[j:k] + tour[i:j]

    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = local_search(current_tour, current_len)
    best_tour, best_len = list(current_tour), current_len

    temp = 0.02
    while time.time() - start_time < time_limit * 0.90:
        kicked_tour = double_bridge_kick(list(current_tour))
        kicked_len = get_tour_length(kicked_tour)
        new_tour, new_len = local_search(kicked_tour, kicked_len)
        
        if new_len < current_len or random.random() < np.exp((current_len - new_len) / temp):
            current_tour, current_len = new_tour, new_len
            if current_len < best_len:
                best_tour, best_len = list(current_tour), current_len
        
        temp *= 0.995

    return best_tour
