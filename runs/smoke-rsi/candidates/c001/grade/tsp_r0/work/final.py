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
    
    # Precompute candidate list (nearest neighbors)
    k_neighbors = min(25, n - 1)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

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
            best_d = 1e18
            best_node = -1
            for node in unvisited:
                d = dist_matrix[curr, node]
                if d < best_d:
                    best_d = d
                    best_node = node
            curr = best_node
            unvisited.remove(curr)
            tour.append(curr)
        return tour

    def local_search(tour, current_len, deadline):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            if time.time() > deadline:
                break
            
            for u_idx in range(n):
                u = tour[u_idx]
                if dlb[u]:
                    continue
                
                node_improved = False
                # 2-opt
                v_idx = (u_idx + 1) % n
                v = tour[v_idx]
                d_uv = dist_matrix[u, v]
                
                for w in candidates[u]:
                    w_idx = pos[w]
                    wn_idx = (w_idx + 1) % n
                    wn = tour[wn_idx]
                    if w == v or wn == u:
                        continue
                    
                    gain = (dist_matrix[u, w] + dist_matrix[v, wn]) - (d_uv + dist_matrix[w, wn])
                    if gain < -1e-7:
                        # Reverse segment [v_idx, w_idx]
                        if v_idx < w_idx:
                            tour[v_idx:w_idx+1] = tour[v_idx:w_idx+1][::-1]
                        else:
                            seg = (tour[v_idx:] + tour[:w_idx+1])[::-1]
                            split = n - v_idx
                            tour[v_idx:] = seg[:split]
                            tour[:w_idx+1] = seg[split:]
                        
                        for k in range(n): pos[tour[k]] = k
                        current_len += gain
                        node_improved = True
                        dlb[u] = dlb[v] = dlb[w] = dlb[wn] = False
                        break
                
                if node_improved:
                    improved = True
                    continue

                # Or-opt (Length 1, 2, 3)
                for length in [1, 2, 3]:
                    v_idx_end = (u_idx + length - 1) % n
                    u_node, v_node = tour[u_idx], tour[v_idx_end]
                    prev_u_idx = (u_idx - 1) % n
                    prev_u = tour[prev_u_idx]
                    next_v_idx = (v_idx_end + 1) % n
                    next_v = tour[next_v_idx]
                    remove_gain = dist_matrix[prev_u, next_v] - (dist_matrix[prev_u, u_node] + dist_matrix[v_node, next_v])
                    
                    for neighbor in candidates[u_node]:
                        ins_idx = pos[neighbor]
                        ins_next_idx = (ins_idx + 1) % n
                        ins_next = tour[ins_next_idx]
                        
                        # Check if neighbor is inside or adjacent to the segment
                        is_invalid = False
                        for k in range(length):
                            if tour[(u_idx + k) % n] == neighbor:
                                is_invalid = True
                                break
                        if is_invalid or neighbor == prev_u:
                            continue
                        
                        insert_gain = (dist_matrix[neighbor, u_node] + dist_matrix[v_node, ins_next]) - dist_matrix[neighbor, ins_next]
                        if remove_gain + insert_gain < -1e-7:
                            if u_idx + length <= n:
                                segment = tour[u_idx:u_idx+length]
                                del tour[u_idx:u_idx+length]
                            else:
                                segment = tour[u_idx:] + tour[:(u_idx+length)%n]
                                del tour[u_idx:]
                                del tour[:(u_idx+length)%n]
                            
                            # Re-find insertion point after deletion
                            new_ins_idx = -1
                            for i, node in enumerate(tour):
                                if node == neighbor:
                                    new_ins_idx = i + 1
                                    break
                            tour[new_ins_idx:new_ins_idx] = segment
                            for k in range(n): pos[tour[k]] = k
                            current_len += (remove_gain + insert_gain)
                            node_improved = True
                            dlb[u_node] = dlb[prev_u] = dlb[next_v] = dlb[neighbor] = dlb[ins_next] = False
                            break
                    if node_improved: break
                
                if node_improved:
                    improved = True
                else:
                    dlb[u] = True
                    
        return tour, current_len

    def double_bridge_kick(tour):
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx[0], idx[1], idx[2], idx[3]
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    deadline = start_time + time_limit * 0.95
    best_tour = nearest_neighbor()
    best_len = get_tour_length(best_tour)
    best_tour, best_len = local_search(best_tour, best_len, deadline)

    curr_tour, curr_len = list(best_tour), best_len
    while time.time() < deadline:
        kicked_tour = double_bridge_kick(curr_tour)
        kicked_len = get_tour_length(kicked_tour)
        new_tour, new_len = local_search(kicked_tour, kicked_len, deadline)
        
        if new_len < curr_len + 1e-7:
            curr_tour, curr_len = new_tour, new_len
            if curr_len < best_len:
                best_tour, best_len = list(curr_tour), curr_len
        elif random.random() < 0.01: # Simulated Annealing-like acceptance
            curr_tour, curr_len = new_tour, new_len

    return [int(x) for x in best_tour]
