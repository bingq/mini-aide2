import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))
    
    # Precompute candidate neighbors (top K), sorted by distance
    K = min(n - 1, 20)
    neighbors_list = []
    for i in range(n):
        row = dist_matrix[i]
        idx = np.argpartition(row, K + 1)[:K + 1]
        idx = idx[idx != i]
        idx = idx[np.argsort(row[idx])]
        neighbors_list.append(idx)

    def get_farthest_insertion_tour():
        tour = [0]
        unvisited = list(range(1, n))
        dists = dist_matrix[0, unvisited]
        second_node = unvisited.pop(np.argmax(dists))
        tour.append(second_node)
        min_dists = np.minimum(dist_matrix[0, :], dist_matrix[second_node, :])
        while unvisited:
            farthest_idx = np.argmax(min_dists[unvisited])
            u = unvisited.pop(farthest_idx)
            best_gain, best_pos = float('inf'), -1
            for i in range(len(tour)):
                j = (i + 1) % len(tour)
                gain = dist_matrix[tour[i], u] + dist_matrix[u, tour[j]] - dist_matrix[tour[i], tour[j]]
                if gain < best_gain:
                    best_gain, best_pos = gain, j
            tour.insert(best_pos, u)
            min_dists = np.minimum(min_dists, dist_matrix[u, :])
        return tour

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def local_search(tour, length, pos, dlb):
        improved = True
        while improved:
            improved = False
            if time.time() - start_time > 0.85 * time_limit:
                break
            
            for i in range(n):
                u1 = tour[i]
                if dlb[u1]: continue
                
                u2_idx = (i + 1) % n
                u2 = tour[u2_idx]
                node_improved = False
                
                # 2-opt
                for v1 in neighbors_list[u1]:
                    v1_idx = pos[v1]
                    v2_idx = (v1_idx + 1) % n
                    v2 = tour[v2_idx]
                    if v1 == u2 or v2 == u1: continue
                    
                    delta = (dist_matrix[u1, v1] + dist_matrix[u2, v2]) - (dist_matrix[u1, u2] + dist_matrix[v1, v2])
                    if delta < -1e-7:
                        if i < v1_idx:
                            tour[i+1:v1_idx+1] = tour[i+1:v1_idx+1][::-1]
                            for k in range(i + 1, v1_idx + 1): pos[tour[k]] = k
                        else:
                            part = (tour[i+1:] + tour[:v1_idx+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:], tour[:v1_idx+1] = part[:split], part[split:]
                            for k in range(i + 1, n): pos[tour[k]] = k
                            for k in range(0, v1_idx + 1): pos[tour[k]] = k
                        
                        length += delta
                        node_improved = improved = True
                        dlb[u1] = dlb[u2] = dlb[v1] = dlb[v2] = False
                        u2 = tour[(i + 1) % n]
                        break
                
                # 2.5-opt (Node Insertion)
                if not node_improved:
                    u0 = tour[(i - 1) % n]
                    removal_gain = dist_matrix[u0, u2] - (dist_matrix[u0, u1] + dist_matrix[u1, u2])
                    for v1 in neighbors_list[u1]:
                        v1_idx = pos[v1]
                        v2_idx = (v1_idx + 1) % n
                        v2 = tour[v2_idx]
                        if v1 == u0 or v1 == u1 or v2 == u1: continue
                        
                        insertion_gain = dist_matrix[v1, u1] + dist_matrix[u1, v2] - dist_matrix[v1, v2]
                        if removal_gain + insertion_gain < -1e-7:
                            node = tour.pop(i)
                            new_pos = pos[v1]
                            if i < new_pos: tour.insert(new_pos, node)
                            else: tour.insert(new_pos + 1, node)
                            for k in range(n): pos[tour[k]] = k
                            length += (removal_gain + insertion_gain)
                            node_improved = improved = True
                            dlb[u0] = dlb[u1] = dlb[u2] = dlb[v1] = dlb[v2] = False
                            break

                if not node_improved:
                    dlb[u1] = True
        return tour, length

    def double_bridge_kick(tour):
        p = sorted(random.sample(range(n), 4))
        return tour[p[0]:p[1]] + tour[p[2]:p[3]] + tour[p[1]:p[2]] + tour[p[3]:] + tour[:p[0]]

    # Initial solution
    current_tour = get_farthest_insertion_tour()
    current_len = get_tour_length(current_tour)
    pos = [0] * n
    for i, node in enumerate(current_tour): pos[node] = i
    dlb = [False] * n
    
    current_tour, current_len = local_search(current_tour, current_len, pos, dlb)
    best_tour, best_len = list(current_tour), current_len

    # ILS Loop
    while time.time() - start_time < 0.95 * time_limit:
        kicked_tour = double_bridge_kick(current_tour)
        k_pos = [0] * n
        for i, node in enumerate(kicked_tour): k_pos[node] = i
        k_dlb = [False] * n
        
        new_tour, new_len = local_search(kicked_tour, get_tour_length(kicked_tour), k_pos, k_dlb)
        
        if new_len < current_len + 1e-7:
            current_tour, current_len = new_tour, new_len
            pos = k_pos
            if current_len < best_len:
                best_tour, best_len = list(current_tour), current_len
        elif random.random() < 0.02:
            current_tour, current_len = new_tour, new_len
            pos = k_pos
            
        if random.random() < 0.05:
            current_tour = list(best_tour)
            current_len = best_len
            for i, node in enumerate(current_tour): pos[node] = i

    return best_tour
