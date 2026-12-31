import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dists = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))

    # Precompute sorted neighbors for each node (excluding itself)
    num_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dists, axis=1)[:, 1:num_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dists[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor_tour(start_node):
        unvisited = list(range(n))
        unvisited.remove(start_node)
        tour = [start_node]
        current = start_node
        while unvisited:
            # Faster min search
            d_row = dists[current]
            next_node = unvisited[0]
            min_d = d_row[next_node]
            min_idx = 0
            for i in range(1, len(unvisited)):
                d = d_row[unvisited[i]]
                if d < min_d:
                    min_d = d
                    next_node = unvisited[i]
                    min_idx = i
            unvisited.pop(min_idx)
            tour.append(next_node)
            current = next_node
        return tour

    def local_search(tour, dlb):
        pos = [0] * n
        for idx, node in enumerate(tour):
            pos[node] = idx
        
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_prev_idx = (i - 1) % n
                u_next = tour[u_next_idx]
                u_prev = tour[u_prev_idx]
                
                # 2-opt moves
                found_move = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_prev or v == u or v == u_next:
                        continue
                    
                    # Gain: d(u, u_next) + d(v, v_next) - (d(u, v) + d(u_next, v_next))
                    if dists[u, u_next] + dists[v, v_next] > dists[u, v] + dists[u_next, v_next]:
                        # Reverse segment
                        if i < v_idx:
                            tour[i+1:v_idx+1] = tour[i+1:v_idx+1][::-1]
                        else:
                            part = tour[i+1:] + tour[:v_idx+1]
                            part = part[::-1]
                            tour[i+1:] = part[:n-i-1]
                            tour[:v_idx+1] = part[n-i-1:]
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = found_move = True
                        break
                
                if found_move: continue

                # 2.5-opt (Node Relocation)
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u or v == u_prev or v_next == u:
                        continue
                    
                    # Gain: d(u_prev, u) + d(u, u_next) + d(v, v_next) - (d(u_prev, u_next) + d(v, u) + d(u, v_next))
                    if dists[u_prev, u] + dists[u, u_next] + dists[v, v_next] > \
                       dists[u_prev, u_next] + dists[v, u] + dists[u, v_next]:
                        
                        node = tour.pop(i)
                        new_v_idx = pos[v] # re-fetch after pop
                        insert_pos = (new_v_idx + 1) % n
                        if insert_pos == 0 and new_v_idx == n - 2:
                            tour.append(node)
                        else:
                            tour.insert(insert_pos, node)
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[u_prev] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = found_move = True
                        break
                
                if not found_move:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.95:
                break
        return tour

    def double_bridge(tour):
        n = len(tour)
        idx = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = idx
        return tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]

    # Initial solution
    best_tour = nearest_neighbor_tour(0)
    dlb = [False] * n
    best_tour = local_search(best_tour, dlb)
    best_len = get_tour_length(best_tour)
    
    current_tour = list(best_tour)
    
    # ILS Loop
    while time.time() - start_time < time_limit * 0.85:
        perturbed = double_bridge(current_tour)
        dlb = [False] * n
        candidate = local_search(perturbed, dlb)
        candidate_len = get_tour_length(candidate)
        
        if candidate_len < best_len:
            best_tour = list(candidate)
            best_len = candidate_len
            current_tour = list(candidate)
        else:
            # Acceptance: only better (Greedy)
            current_tour = list(best_tour)

    return best_tour
