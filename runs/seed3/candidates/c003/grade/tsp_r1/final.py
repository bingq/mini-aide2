import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate list (nearest neighbors)
    K = min(n - 1, 25)
    candidate_list = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def farthest_insertion():
        idx = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)
        tour = [idx[0], idx[1]]
        unvisited = set(range(n))
        unvisited.remove(idx[0])
        unvisited.remove(idx[1])
        
        dist_to_tour = np.minimum(dist_matrix[:, idx[0]], dist_matrix[:, idx[1]])
        
        while unvisited:
            farthest_node = -1
            max_d = -1.0
            for node in unvisited:
                if dist_to_tour[node] > max_d:
                    max_d = dist_to_tour[node]
                    farthest_node = node
            
            unvisited.remove(farthest_node)
            best_inc = float('inf')
            insert_pos = 0
            for i in range(len(tour)):
                u, v = tour[i], tour[(i + 1) % len(tour)]
                inc = dist_matrix[u, farthest_node] + dist_matrix[farthest_node, v] - dist_matrix[u, v]
                if inc < best_inc:
                    best_inc = inc
                    insert_pos = i + 1
            tour.insert(insert_pos, farthest_node)
            dist_to_tour = np.minimum(dist_to_tour, dist_matrix[:, farthest_node])
        return tour

    def local_search(tour, end_time):
        best_tour = list(tour)
        pos = [0] * n
        for i, node in enumerate(best_tour):
            pos[node] = i
            
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                if time.time() > end_time:
                    return best_tour
                
                u = best_tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                u_prev = best_tour[i - 1]
                d_uprev_u = dist_matrix[u_prev, u]
                
                # 2-opt
                for v in candidate_list[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = best_tour[v_next_idx]
                    if v == u_prev or v_next == u:
                        continue
                    
                    if (dist_matrix[u_prev, v] + dist_matrix[u, v_next]) < (d_uprev_u + dist_matrix[v, v_next]) - 1e-9:
                        if i <= v_idx:
                            best_tour[i:v_idx+1] = best_tour[i:v_idx+1][::-1]
                        else:
                            part = (best_tour[i:] + best_tour[:v_idx+1])[::-1]
                            split = n - i
                            best_tour[i:] = part[:split]
                            best_tour[:v_idx+1] = part[split:]
                        
                        for idx in range(n): pos[best_tour[idx]] = idx
                        dlb[u_prev] = dlb[u] = dlb[v] = dlb[v_next] = False
                        node_improved = improved = True
                        break
                
                if node_improved: continue

                # Or-opt 1 & 2
                for length in [1, 2]:
                    if n <= length + 2: continue
                    u_next_idx = (i + length) % n
                    u_end = best_tour[(i + length - 1) % n]
                    u_next = best_tour[u_next_idx]
                    
                    removed_cost = d_uprev_u + dist_matrix[u_end, u_next] - dist_matrix[u_prev, u_next]
                    
                    for v in candidate_list[u]:
                        v_idx = pos[v]
                        v_next_idx = (v_idx + 1) % n
                        v_next = best_tour[v_next_idx]
                        
                        # Check if v is inside the segment to be moved
                        is_in_seg = False
                        for k in range(length):
                            if v == best_tour[(i + k) % n]:
                                is_in_seg = True
                                break
                        if is_in_seg or v_next == u:
                            continue
                        
                        if (dist_matrix[v, u] + dist_matrix[u_end, v_next]) < (removed_cost + dist_matrix[v, v_next]) - 1e-9:
                            seg = [best_tour[(i + k) % n] for k in range(length)]
                            indices = sorted([(i + k) % n for k in range(length)], reverse=True)
                            for idx in indices:
                                best_tour.pop(idx)
                            
                            new_pos = pos[v]
                            # Recalculate insertion point after removal
                            temp_pos = 0
                            for idx, node in enumerate(best_tour):
                                if node == v:
                                    temp_pos = idx
                                    break
                            insert_at = (temp_pos + 1) % (len(best_tour) + 1)
                            for node in reversed(seg):
                                best_tour.insert(insert_at, node)
                            
                            for idx in range(n): pos[best_tour[idx]] = idx
                            dlb[u_prev] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                            node_improved = improved = True
                            break
                    if node_improved: break
                
                if not node_improved:
                    dlb[u] = True
                    
        return best_tour

    def double_bridge_perturb(tour):
        if n < 8:
            res = list(tour)
            random.shuffle(res)
            return res
        p = sorted(random.sample(range(1, n), 3))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    # Initial solution
    current_tour = farthest_insertion()
    current_tour = local_search(current_tour, start_time + time_limit * 0.35)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.92:
        perturbed = double_bridge_perturb(best_tour)
        refined = local_search(perturbed, start_time + time_limit * 0.96)
        refined_len = get_tour_length(refined)
        
        if refined_len < best_len:
            best_len = refined_len
            best_tour = list(refined)
            
    return best_tour
