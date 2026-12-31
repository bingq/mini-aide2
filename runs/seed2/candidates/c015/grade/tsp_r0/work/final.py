import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=2))
    
    # Precompute neighbor lists (top 20 nearest neighbors for speed)
    k_neighbors = min(n - 1, 20)
    neighbor_lists = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def local_search(tour, best_len):
        dlb = [False] * n
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        improved = True
        while improved:
            improved = False
            if time.time() - start_time > time_limit * 0.85:
                break
            
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dist_matrix[u, v]
                
                # 1. 2-opt moves
                for neighbor in neighbor_lists[u]:
                    j = pos[neighbor]
                    # Check 2-opt feasibility
                    if j == i or j == u_next_idx or (j + 1) % n == i:
                        continue
                    
                    neighbor_next_idx = (j + 1) % n
                    neighbor_next = tour[neighbor_next_idx]
                    
                    delta = (dist_matrix[u, neighbor] + dist_matrix[v, neighbor_next]) - \
                            (dist_uv + dist_matrix[neighbor, neighbor_next])
                    
                    if delta < -1e-7:
                        # Standardize i < j for slicing
                        idx_v, idx_n = u_next_idx, j
                        if idx_v < idx_n:
                            tour[idx_v:idx_n+1] = tour[idx_v:idx_n+1][::-1]
                        else:
                            # Wrap around case
                            part = (tour[idx_v:] + tour[:idx_n+1])[::-1]
                            split = n - idx_v
                            tour[idx_v:] = part[:split]
                            tour[:idx_n+1] = part[split:]
                        
                        # Update positions only for moved nodes
                        for k in range(n): pos[tour[k]] = k
                        best_len += delta
                        node_improved = True
                        break
                
                if node_improved:
                    dlb[u] = dlb[v] = dlb[tour[(i-1)%n]] = dlb[tour[(i+2)%n]] = False
                    improved = True
                    continue

                # 2. Or-opt moves (segments of length 3, 2, 1)
                for length in [3, 2, 1]:
                    if n <= length + 2: continue
                    
                    s1_idx = i
                    seg = [tour[(s1_idx + k) % n] for k in range(length)]
                    prev_node = tour[(s1_idx - 1) % n]
                    next_node = tour[(s1_idx + length) % n]
                    
                    removal_gain = dist_matrix[prev_node, seg[0]] + \
                                   dist_matrix[seg[-1], next_node] - \
                                   dist_matrix[prev_node, next_node]
                    
                    for neighbor in neighbor_lists[seg[0]]:
                        ins_p1 = neighbor
                        if ins_p1 in seg: continue
                        ins_p1_idx = pos[ins_p1]
                        ins_p2_idx = (ins_p1_idx + 1) % n
                        ins_p2 = tour[ins_p2_idx]
                        if ins_p2 in seg: continue
                        
                        insertion_cost = dist_matrix[ins_p1, seg[0]] + \
                                         dist_matrix[seg[-1], ins_p2] - \
                                         dist_matrix[ins_p1, ins_p2]
                        
                        if insertion_cost - removal_gain < -1e-7:
                            # Efficiently move segment
                            nodes_to_remove = set(seg)
                            new_tour = [node for node in tour if node not in nodes_to_remove]
                            # Find new index of ins_p1
                            for k in range(len(new_tour)):
                                if new_tour[k] == ins_p1:
                                    tour[:] = new_tour[:k+1] + seg + new_tour[k+1:]
                                    break
                            for k in range(n): pos[tour[k]] = k
                            best_len += (insertion_cost - removal_gain)
                            node_improved = True
                            break
                    if node_improved: break
                
                if node_improved:
                    dlb[u] = False
                    improved = True
                else:
                    dlb[u] = True
                    
        return tour, best_len

    def double_bridge(tour):
        n = len(tour)
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    def nearest_neighbor():
        visited = [False] * n
        curr = np.random.randint(0, n)
        tour = [curr]
        visited[curr] = True
        for _ in range(n - 1):
            nxt = -1
            for neighbor in neighbor_lists[curr]:
                if not visited[neighbor]:
                    nxt = neighbor
                    break
            if nxt == -1:
                best_d = 1e18
                for j in range(n):
                    if not visited[j]:
                        d = dist_matrix[curr, j]
                        if d < best_d:
                            best_d, nxt = d, j
            tour.append(nxt)
            visited[nxt] = True
            curr = nxt
        return tour

    # Initial solution
    best_tour = nearest_neighbor()
    best_len = get_tour_length(best_tour)
    best_tour, best_len = local_search(best_tour, best_len)
    
    current_tour = list(best_tour)
    current_len = best_len

    # ILS Loop
    temp = 0.02
    iters = 0
    
    while time.time() - start_time < time_limit * 0.96:
        perturbed_tour = double_bridge(current_tour)
        p_len = get_tour_length(perturbed_tour)
        new_tour, new_len = local_search(perturbed_tour, p_len)
        
        if new_len < current_len + 1e-7 or np.random.random() < np.exp((current_len - new_len) / temp):
            current_tour = new_tour
            current_len = new_len
            if new_len < best_len - 1e-7:
                best_tour = list(new_tour)
                best_len = new_len
                iters = 0
            else:
                iters += 1
        else:
            iters += 1
        
        if iters > 40:
            current_tour = nearest_neighbor()
            current_len = get_tour_length(current_tour)
            current_tour, current_len = local_search(current_tour, current_len)
            iters = 0
            temp = 0.02
        
        temp *= 0.99
        if temp < 1e-5: temp = 1e-5

    return best_tour
