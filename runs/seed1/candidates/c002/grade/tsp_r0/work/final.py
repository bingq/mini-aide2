import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))
    
    # Precompute candidate lists (nearest neighbors)
    K = min(n - 1, 25)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def local_search(tour, current_len, start_t, limit):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_t > limit:
                    return tour, current_len
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                found_improvement = False
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                
                # 1. 2-opt moves
                for v in candidates[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    d_curr = dist_matrix[u, u_next] + dist_matrix[v, v_next]
                    d_new = dist_matrix[u, v] + dist_matrix[u_next, v_next]
                    
                    if d_new < d_curr - 1e-7:
                        a, b = i, v_idx
                        if a > b: a, b = b, a
                        # Reverse segment tour[a+1...b]
                        tour[a+1:b+1] = tour[a+1:b+1][::-1]
                        for idx in range(a + 1, b + 1):
                            pos[tour[idx]] = idx
                        current_len += (d_new - d_curr)
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_improvement = True
                        break

                # 2. Or-opt (Segment Relocation for lengths 1, 2, 3)
                if not found_improvement:
                    for length in [1, 2, 3]:
                        if found_improvement: break
                        if n <= length + 2: continue
                        
                        # Segment to move: tour[i : i+length] (handling wrap-around)
                        if i + length <= n:
                            seg_indices = list(range(i, i + length))
                        else:
                            seg_indices = list(range(i, n)) + list(range(0, (i + length) % n))
                        
                        seg_nodes = [tour[idx] for idx in seg_indices]
                        u_prev = tour[(i - 1) % n]
                        u_last = seg_nodes[-1]
                        u_after = tour[(i + length) % n]
                        
                        d_remove = dist_matrix[u_prev, u] + dist_matrix[u_last, u_after] - dist_matrix[u_prev, u_after]
                        
                        for v in candidates[u]:
                            v_idx = pos[v]
                            if v_idx in seg_indices: continue
                            v_next_idx = (v_idx + 1) % n
                            v_next = tour[v_next_idx]
                            if v_next_idx in seg_indices: continue
                            
                            d_insert = dist_matrix[v, u] + dist_matrix[u_last, v_next] - dist_matrix[v, v_next]
                            if d_insert < d_remove - 1e-7:
                                # Efficient relocation using list slicing
                                nodes_to_keep = [node for idx, node in enumerate(tour) if idx not in seg_indices]
                                new_v_idx = 0
                                for k, node in enumerate(nodes_to_keep):
                                    if node == v:
                                        new_v_idx = k
                                        break
                                tour[:] = nodes_to_keep[:new_v_idx+1] + seg_nodes + nodes_to_keep[new_v_idx+1:]
                                
                                for k, node_k in enumerate(tour):
                                    pos[node_k] = k
                                current_len += (d_insert - d_remove)
                                dlb[u] = dlb[u_prev] = dlb[u_after] = dlb[v] = dlb[v_next] = False
                                found_improvement = True
                                break

                if found_improvement:
                    improved = True
                else:
                    dlb[u] = True
        return tour, current_len

    def get_randomized_nn_tour():
        start_node = random.randint(0, n - 1)
        tour = [start_node]
        unvisited = set(range(n))
        unvisited.remove(start_node)
        curr = start_node
        while unvisited:
            nn = sorted(list(unvisited), key=lambda x: dist_matrix[curr, x])
            next_node = nn[0] if (random.random() > 0.15 or len(nn) == 1) else nn[1]
            unvisited.remove(next_node)
            tour.append(next_node)
            curr = next_node
        return tour

    best_tour = get_randomized_nn_tour()
    best_len = get_tour_length(best_tour)
    best_tour, best_len = local_search(best_tour, best_len, start_time, time_limit * 0.2)
    
    current_tour, current_len = list(best_tour), best_len
    iters_since_improvement = 0

    while time.time() - start_time < time_limit * 0.9:
        if iters_since_improvement > 40:
            temp_tour = get_randomized_nn_tour()
            temp_len = get_tour_length(temp_tour)
            current_tour, current_len = local_search(temp_tour, temp_len, start_time, time_limit * 0.95)
            iters_since_improvement = 0
        else:
            # Double-bridge perturbation
            p = sorted(random.sample(range(1, n), 3))
            new_tour = current_tour[:p[0]] + current_tour[p[2]:] + current_tour[p[1]:p[2]] + current_tour[p[0]:p[1]]
            new_len = get_tour_length(new_tour)
            new_tour, new_len = local_search(new_tour, new_len, start_time, time_limit * 0.95)
            
            if new_len < current_len - 1e-7:
                current_tour, current_len = new_tour, new_len
                if current_len < best_len - 1e-7:
                    best_tour, best_len = list(current_tour), current_len
                    iters_since_improvement = 0
                else:
                    iters_since_improvement += 1
            elif random.random() < 0.02:
                current_tour, current_len = new_tour, new_len
                iters_since_improvement += 1
            else:
                iters_since_improvement += 1

    return best_tour
