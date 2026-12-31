import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))
    
    # Precompute candidate lists (25 nearest neighbors for better coverage)
    candidates = []
    for i in range(n):
        near_indices = np.argsort(dist_matrix[i])
        candidates.append(near_indices[1:min(26, n)].tolist())

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def farthest_insertion_tour():
        unvisited = list(range(1, n))
        tour = [0, np.argmax(dist_matrix[0])]
        unvisited.remove(tour[1])
        while unvisited:
            best_node = -1
            max_min_dist = -1.0
            for u in unvisited:
                min_dist = min(dist_matrix[u, v] for v in tour)
                if min_dist > max_min_dist:
                    max_min_dist = min_dist
                    best_node = u
            best_pos = -1
            min_insertion_cost = float('inf')
            for i in range(len(tour)):
                u, v = tour[i], tour[(i + 1) % len(tour)]
                cost = dist_matrix[u, best_node] + dist_matrix[best_node, v] - dist_matrix[u, v]
                if cost < min_insertion_cost:
                    min_insertion_cost = cost
                    best_pos = i + 1
            tour.insert(best_pos, best_node)
            unvisited.remove(best_node)
        return tour

    def local_search(tour, tour_pos, dl_bits):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dl_bits[u]: continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                found_improvement = False
                
                # 1. Try 2-opt moves
                for v in candidates[u]:
                    if v == u or v == u_next: continue
                    v_idx = tour_pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    if v_next == u: continue
                    
                    if dist_matrix[u, v] + dist_matrix[u_next, v_next] < dist_matrix[u, u_next] + dist_matrix[v, v_next] - 1e-9:
                        if i < v_idx:
                            tour[i+1 : v_idx+1] = tour[i+1 : v_idx+1][::-1]
                        else:
                            part = tour[i+1:] + tour[:v_idx+1]
                            part = part[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:v_idx+1] = part[split:]
                        
                        # Update positions and DL bits
                        for k in range(n): tour_pos[tour[k]] = k
                        dl_bits[u] = dl_bits[u_next] = dl_bits[v] = dl_bits[v_next] = False
                        improved = found_improvement = True
                        break
                
                if found_improvement: continue
                
                # 2. Try Or-opt (relocate segment of length 1, 2, or 3)
                u_prev = tour[(i - 1) % n]
                for length in [1, 2, 3]:
                    if n <= length + 3: continue
                    seg_indices = [(i + k) % n for k in range(length)]
                    seg_nodes = [tour[idx] for idx in seg_indices]
                    u_first = seg_nodes[0]
                    u_last = seg_nodes[-1]
                    u_prev = tour[(i - 1) % n]
                    u_after = tour[(i + length) % n]
                    
                    removal_gain = dist_matrix[u_prev, u_after] - dist_matrix[u_prev, u_first] - dist_matrix[u_last, u_after]
                    
                    for v in candidates[u_first]:
                        if v in seg_nodes or v == u_prev: continue
                        v_idx = tour_pos[v]
                        v_next = tour[(v_idx + 1) % n]
                        if v_next in seg_nodes: continue
                        
                        insertion_gain = dist_matrix[v, u_first] + dist_matrix[u_last, v_next] - dist_matrix[v, v_next]
                        if removal_gain + insertion_gain < -1e-9:
                            # Perform relocation
                            new_tour = []
                            nodes_to_remove = set(seg_nodes)
                            for node in tour:
                                if node not in nodes_to_remove:
                                    new_tour.append(node)
                                    if node == v:
                                        new_tour.extend(seg_nodes)
                            tour[:] = new_tour
                            for k in range(n): tour_pos[tour[k]] = k
                            dl_bits[u_prev] = dl_bits[u_after] = dl_bits[v] = dl_bits[v_next] = False
                            for sn in seg_nodes: dl_bits[sn] = False
                            improved = found_improvement = True
                            break
                    if found_improvement: break
                
                if not found_improvement:
                    dl_bits[u] = True
            if time.time() - start_time > time_limit * 0.95: break
        return tour

    def double_bridge_kick(tour):
        a, b, c = sorted(np.random.choice(range(1, n-1), 3, replace=False))
        return tour[0:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    current_tour = farthest_insertion_tour()
    tour_pos = [0] * n
    for i, node in enumerate(current_tour): tour_pos[node] = i
    
    current_tour = local_search(current_tour, tour_pos, [False] * n)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)
    
    # ILS with Simulated Annealing acceptance
    temp = best_len * 0.01 / n # Initial temperature scaled by tour density
    while time.time() - start_time < time_limit * 0.9:
        kicked_tour = double_bridge_kick(current_tour)
        k_pos = [0] * n
        for i, node in enumerate(kicked_tour): k_pos[node] = i
        
        refined_tour = local_search(kicked_tour, k_pos, [False] * n)
        refined_len = get_tour_length(refined_tour)
        
        if refined_len < best_len:
            best_tour = list(refined_tour)
            best_len = refined_len
            current_tour = list(refined_tour)
        else:
            curr_len = get_tour_length(current_tour)
            if np.exp((curr_len - refined_len) / temp) > np.random.random():
                current_tour = list(refined_tour)
        temp *= 0.99

    return best_tour
