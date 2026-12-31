import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))
    
    # Precompute neighbor lists (top K nearest neighbors for each node)
    K = min(n - 1, 50)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor(start_node):
        unvisited = np.ones(n, dtype=bool)
        tour = [start_node]
        unvisited[start_node] = False
        current = start_node
        for _ in range(n - 1):
            dists = dist_matrix[current]
            dists_masked = np.where(unvisited, dists, np.inf)
            next_node = np.argmin(dists_masked)
            tour.append(next_node)
            unvisited[next_node] = False
            current = next_node
        return tour

    def local_search(tour, end_time):
        tour = list(tour)
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            if time.time() > end_time:
                break
            
            for i in range(n):
                node_i = tour[i]
                if dlb[node_i]:
                    continue
                
                node_next_i = tour[(i + 1) % n]
                dist_i_next = dist_matrix[node_i, node_next_i]
                found_move = False
                
                # 1. 2-opt with neighbor list
                for node_j in neighbors[node_i]:
                    j = pos[node_j]
                    if j == i or j == (i - 1) % n or j == (i + 1) % n:
                        continue
                    
                    node_next_j = tour[(j + 1) % n]
                    # Gain: (i, i+1), (j, j+1) -> (i, j), (i+1, j+1)
                    if dist_matrix[node_i, node_j] + dist_matrix[node_next_i, node_next_j] < \
                       dist_i_next + dist_matrix[node_j, node_next_j] - 1e-9:
                        
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                            for k in range(i + 1, j + 1): pos[tour[k]] = k
                        else:
                            # Handle wrap-around implicitly by reversing the smaller segment
                            # For simplicity in Python, we often just slice.
                            # If j < i, the segment is tour[j+1...i]
                            tour[j+1:i+1] = tour[j+1:i+1][::-1]
                            for k in range(j + 1, i + 1): pos[tour[k]] = k
                        
                        dlb[node_i] = dlb[node_next_i] = dlb[node_j] = dlb[node_next_j] = False
                        improved = found_move = True
                        break
                
                if found_move: continue

                # 2. Or-opt (1, 2, 3 node segment insertions)
                prev_i = tour[(i - 1) % n]
                for length in [1, 2, 3]:
                    if i + length >= n: continue
                    seg = tour[i : i+length]
                    node_last_seg = seg[-1]
                    node_after_seg = tour[(i + length) % n]
                    removal_gain = dist_matrix[prev_i, node_i] + dist_matrix[node_last_seg, node_after_seg] - dist_matrix[prev_i, node_after_seg]
                    
                    for node_j in neighbors[node_i]:
                        j = pos[node_j]
                        if i <= j < i + length or j == (i - 1) % n:
                            continue
                        
                        node_next_j = tour[(j + 1) % n]
                        insertion_cost = dist_matrix[node_j, node_i] + dist_matrix[node_last_seg, node_next_j] - dist_matrix[node_j, node_next_j]
                        
                        if insertion_cost < removal_gain - 1e-9:
                            del tour[i:i+length]
                            new_pos_j = pos[node_j]
                            insert_idx = new_pos_j + 1 if new_pos_j < i else new_pos_j - length + 1
                            tour[insert_idx:insert_idx] = seg
                            # Update pos array for the affected range
                            for k in range(min(i, insert_idx), max(i + length, insert_idx + length)):
                                pos[tour[k % n]] = k % n
                            dlb[prev_i] = dlb[node_i] = dlb[node_after_seg] = dlb[node_j] = dlb[node_next_j] = False
                            improved = found_move = True
                            break
                    if found_move: break

                if not found_move:
                    dlb[node_i] = True
                    
        return tour

    def double_bridge_kick(tour):
        # A 4-opt move that cannot be undone by 2-opt
        n_tour = len(tour)
        # Pick 4 random split points
        pts = sorted(np.random.choice(range(1, n_tour), 3, replace=False))
        i, j, k = pts
        # A-B-C-D -> A-D-C-B
        return tour[:i] + tour[k:] + tour[j:k] + tour[i:j]

    # Initial Solution: Try multiple start nodes for Nearest Neighbor
    best_init_tour = None
    best_init_len = float('inf')
    # Sample 15 starting points to find a strong initial tour
    for start_node in range(0, n, max(1, n // 15)):
        temp_tour = nearest_neighbor(start_node)
        temp_len = get_tour_length(temp_tour)
        if temp_len < best_init_len:
            best_init_len = temp_len
            best_init_tour = temp_tour

    current_tour = local_search(best_init_tour, start_time + time_limit * 0.2)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)

    # ILS Loop
    while time.time() - start_time < time_limit * 0.94:
        kicked = double_bridge_kick(current_tour)
        refined = local_search(kicked, start_time + time_limit * 0.97)
        refined_len = get_tour_length(refined)
        
        if refined_len < best_len:
            best_len = refined_len
            best_tour = list(refined)
            current_tour = list(refined)
        else:
            # Acceptance: Accept if it's within 0.3% of current or with a small probability
            # This helps avoid getting stuck in a single local basin.
            curr_len = get_tour_length(current_tour)
            if refined_len < curr_len * 1.003 or np.random.random() < 0.02:
                current_tour = refined

    return best_tour
