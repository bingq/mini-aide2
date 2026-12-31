import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=2))

    # Precompute candidate lists (nearest neighbors)
    # Using 25 neighbors for a good balance between speed and quality
    candidates = [np.argsort(dist_matrix[i])[1:26].tolist() for i in range(n)]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def get_nn_tour(start_node):
        tour = [start_node]
        unvisited = [True] * n
        unvisited[start_node] = False
        curr = start_node
        for _ in range(n - 1):
            next_node = -1
            best_dist = float('inf')
            # Check candidates first
            for cand in candidates[curr]:
                if unvisited[cand]:
                    next_node = cand
                    break
            if next_node == -1:
                # Fallback to all unvisited
                for i in range(n):
                    if unvisited[i]:
                        d = dist_matrix[curr, i]
                        if d < best_dist:
                            best_dist = d
                            next_node = i
            tour.append(next_node)
            unvisited[next_node] = False
            curr = next_node
        return tour

    def local_search_2opt(tour, current_len, pos):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                node_i = tour[i]
                if dlb[node_i]:
                    continue
                
                next_i = (i + 1) % n
                node_ni = tour[next_i]
                dist_i_ni = dist_matrix[node_i, node_ni]
                
                found_improvement = False
                for node_j in candidates[node_i]:
                    j = pos[node_j]
                    # 2-opt swap: edges (i, i+1) and (j, j+1)
                    # New edges: (i, j) and (i+1, j+1)
                    # This requires reversing segment from i+1 to j
                    next_j = (j + 1) % n
                    node_nj = tour[next_j]
                    
                    if j == i or j == next_i or next_j == i:
                        continue
                    
                    delta = (dist_matrix[node_i, node_j] + dist_matrix[node_ni, node_nj]) - \
                            (dist_i_ni + dist_matrix[node_j, node_nj])
                    
                    if delta < -1e-9:
                        # Apply 2-opt swap
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                            for k in range(i + 1, j + 1):
                                pos[tour[k]] = k
                        else:
                            # Wrap-around reversal
                            part = tour[i+1:] + tour[:j+1]
                            part = part[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                            for k in range(i + 1, n): pos[tour[k]] = k
                            for k in range(0, j + 1): pos[tour[k]] = k
                        
                        current_len += delta
                        dlb[node_i] = dlb[node_ni] = dlb[node_j] = dlb[node_nj] = False
                        found_improvement = True
                        improved = True
                        # Re-fetch node_ni as it might have changed
                        node_ni = tour[(i + 1) % n]
                        dist_i_ni = dist_matrix[node_i, node_ni]

                if not found_improvement:
                    dlb[node_i] = True
                
                if time.time() - start_time > time_limit * 0.95:
                    return tour, current_len
        return tour, current_len

    def double_bridge(tour):
        # Standard 4-opt kick
        a, b, c = sorted(np.random.choice(range(1, n-1), 3, replace=False))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    best_tour = get_nn_tour(0)
    best_len = get_tour_length(best_tour)
    pos = [0] * n
    for idx, node in enumerate(best_tour):
        pos[node] = idx
    
    best_tour, best_len = local_search_2opt(best_tour, best_len, pos)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.85:
        curr_tour = double_bridge(best_tour)
        curr_len = get_tour_length(curr_tour)
        for idx, node in enumerate(curr_tour):
            pos[node] = idx
        
        curr_tour, curr_len = local_search_2opt(curr_tour, curr_len, pos)
        
        if curr_len < best_len:
            best_len = curr_len
            best_tour = list(curr_tour)

    return best_tour
