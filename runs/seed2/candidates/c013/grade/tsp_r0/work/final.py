import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))

    # Precompute neighbor lists for speed
    K = min(n - 1, 40)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def farthest_insertion():
        unvisited = list(range(1, n))
        tour = [0]
        dists_to_tour = dist_matrix[0].copy()
        next_node = np.argmax(dists_to_tour)
        tour.append(next_node)
        unvisited.remove(next_node)
        dists_to_tour = np.minimum(dists_to_tour, dist_matrix[next_node])
        while unvisited:
            farthest_node = unvisited[np.argmax(dists_to_tour[unvisited])]
            best_inc, best_idx = float('inf'), -1
            for i in range(len(tour)):
                u, v = tour[i], tour[(i + 1) % len(tour)]
                inc = dist_matrix[u, farthest_node] + dist_matrix[farthest_node, v] - dist_matrix[u, v]
                if inc < best_inc:
                    best_inc, best_idx = inc, i + 1
            tour.insert(best_idx, farthest_node)
            unvisited.remove(farthest_node)
            dists_to_tour = np.minimum(dists_to_tour, dist_matrix[farthest_node])
        return tour

    def local_search(tour, pos, dlb):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]: continue
                
                found_node_improvement = False
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                
                # 1. Try 2-opt moves first
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    if v == u_next or v_next == u: continue
                    
                    if dist_matrix[u, v] + dist_matrix[u_next, v_next] < dist_matrix[u, u_next] + dist_matrix[v, v_next] - 1e-9:
                        # Reverse segment between u_next and v
                        a, b = (i + 1), v_idx
                        if a > b: a, b = b + 1, i
                        tour[a:b+1] = reversed(tour[a:b+1])
                        for idx in range(a, b + 1): pos[tour[idx]] = idx
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        u_next = tour[u_next_idx]
                        improved = found_node_improvement = True

                # 2. Try Or-opt moves (Relocate segments of length 1, 2, 3)
                if not found_node_improvement:
                    for length in [1, 2, 3]:
                        if n <= length + 3: continue
                        # Segment starts at i_start = (i+1)%n
                        i_start = (i + 1) % n
                        i_end = (i + length) % n
                        if i_start + length <= n:
                            seg = tour[i_start:i_start + length]
                        else:
                            seg = tour[i_start:] + tour[:i_end + 1]
                        
                        prev_node = tour[i]
                        next_node = tour[(i + length + 1) % n]
                        removal_gain = dist_matrix[prev_node, seg[0]] + dist_matrix[seg[-1], next_node] - dist_matrix[prev_node, next_node]
                        
                        for v in neighbors[seg[0]]:
                            if v in seg or v == prev_node: continue
                            v_idx = pos[v]
                            v_next_idx = (v_idx + 1) % n
                            v_next = tour[v_next_idx]
                            
                            insertion_cost = dist_matrix[v, seg[0]] + dist_matrix[seg[-1], v_next] - dist_matrix[v, v_next]
                            if insertion_cost < removal_gain - 1e-9:
                                # Efficient relocation using slicing
                                nodes_to_remove = set(seg)
                                tour_no_seg = [node for node in tour if node not in nodes_to_remove]
                                v_idx_new = -1
                                for idx, node in enumerate(tour_no_seg):
                                    if node == v:
                                        v_idx_new = idx
                                        break
                                tour[:] = tour_no_seg[:v_idx_new+1] + seg + tour_no_seg[v_idx_new+1:]
                                for idx, node in enumerate(tour): pos[node] = idx
                                dlb[u] = dlb[prev_node] = dlb[next_node] = dlb[v] = dlb[v_next] = False
                                improved = found_node_improvement = True
                                break
                        if found_node_improvement: break
                
                if not found_node_improvement: dlb[u] = True
            if time.time() - start_time > time_limit * 0.9: break
        return tour

    def double_bridge_perturb(tour, pos):
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx
        new_tour = tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]
        for i, node in enumerate(new_tour): pos[node] = i
        return new_tour

    current_tour = farthest_insertion()
    pos = [0] * n
    for i, node in enumerate(current_tour): pos[node] = i
    dlb = [False] * n
    current_tour = local_search(current_tour, pos, dlb)
    best_tour, best_len = list(current_tour), get_tour_length(current_tour)

    while time.time() - start_time < time_limit * 0.95:
        perturbed = double_bridge_perturb(list(current_tour), pos)
        dlb = [False] * n
        candidate = local_search(perturbed, pos, dlb)
        candidate_len = get_tour_length(candidate)
        if candidate_len < best_len:
            best_tour, best_len = list(candidate), candidate_len
            current_tour = list(candidate)
        elif candidate_len < best_len * 1.005: # Slightly tighter acceptance
            current_tour = list(candidate)

    return best_tour
