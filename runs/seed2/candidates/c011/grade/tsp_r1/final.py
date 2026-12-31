import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))

    # Precompute candidate sets (20 nearest neighbors)
    num_candidates = min(n - 1, 20)
    candidate_set = np.argsort(dist_matrix, axis=1)[:, 1:num_candidates + 1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        curr = 0
        while unvisited:
            # Faster nearest neighbor search
            next_node = -1
            min_d = float('inf')
            for v in unvisited:
                d = dist_matrix[curr, v]
                if d < min_d:
                    min_d = d
                    next_node = v
            tour.append(next_node)
            unvisited.remove(next_node)
            curr = next_node
        return tour

    def apply_2opt(tour, pos, i, j):
        # Reverse segment tour[i+1:j+1]
        if i < j:
            tour[i+1:j+1] = tour[i+1:j+1][::-1]
        else:
            # Wrap around
            seg = tour[i+1:] + tour[:j+1]
            seg = seg[::-1]
            split = n - (i + 1)
            tour[i+1:] = seg[:split]
            tour[:j+1] = seg[split:]
        for k in range(n):
            pos[tour[k]] = k

    def local_search_vnd(tour):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]: continue
                
                node_improved = False
                u_next = tour[(i + 1) % n]
                d_u_unext = dist_matrix[u, u_next]

                # 1. Try 2-opt moves
                for v in candidate_set[u]:
                    j = pos[v]
                    v_next = tour[(j + 1) % n]
                    if v == u_next or v_next == u: continue
                    
                    if d_u_unext + dist_matrix[v, v_next] > dist_matrix[u, v] + dist_matrix[u_next, v_next]:
                        apply_2opt(tour, pos, i, j)
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        node_improved = improved = True
                        break
                
                if node_improved: continue

                # 2. Try 1-node re-insertion
                u_prev = tour[(i - 1) % n]
                gain = dist_matrix[u_prev, u] + dist_matrix[u, u_next] - dist_matrix[u_prev, u_next]
                if gain > 0:
                    for v in candidate_set[u]:
                        j = pos[v]
                        v_next = tour[(j + 1) % n]
                        if v == u_prev or v == u or v == u_next: continue
                        
                        if dist_matrix[v, u] + dist_matrix[u, v_next] - dist_matrix[v, v_next] < gain:
                            # Re-insert u after v
                            node_to_move = tour.pop(i)
                            new_pos_v = pos[v]
                            tour.insert((new_pos_v + 1) % (n), node_to_move)
                            for k in range(n): pos[tour[k]] = k
                            dlb[u_prev] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                            node_improved = improved = True
                            break

                if not node_improved:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        if len(tour) < 8: return tour[:]
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx
        return tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]

    # Initial solution
    current_tour = nearest_neighbor()
    current_tour = local_search_vnd(current_tour)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)

    # ILS Loop
    while time.time() - start_time < time_limit - 0.08:
        # Perturb
        new_tour = double_bridge_kick(current_tour)
        # Local Search
        new_tour = local_search_vnd(new_tour)
        
        new_len = get_tour_length(new_tour)
        if new_len < best_len:
            best_len = new_len
            best_tour = list(new_tour)
            current_tour = list(new_tour)
        elif new_len < best_len * 1.02: # Tightened aspiration
            current_tour = list(new_tour)
            
    return best_tour
