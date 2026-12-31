import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=2))
    
    # Precompute nearest neighbors (top K)
    K = min(n - 1, 20)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        return sum(dist_matrix[tour[i], tour[(i + 1) % n]] for i in range(n))

    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        curr = 0
        while unvisited:
            nxt = min(unvisited, key=lambda x: dist_matrix[curr, x])
            tour.append(nxt)
            unvisited.remove(nxt)
            curr = nxt
        return tour

    def fast_two_opt(tour, tour_len):
        pos = np.zeros(n, dtype=int)
        for i, node in enumerate(tour):
            pos[node] = i
            
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                node_i = tour[i]
                if dlb[node_i]:
                    continue
                
                node_next_i = tour[(i + 1) % n]
                d_i_next = dist_matrix[node_i, node_next_i]
                
                found_improvement = False
                for node_j in neighbors[node_i]:
                    j = pos[node_j]
                    node_next_j = tour[(j + 1) % n]
                    
                    if node_j == node_i or node_j == node_next_i or node_next_j == node_i:
                        continue

                    # 2-opt: replace (i, i+1) and (j, j+1) with (i, j) and (i+1, j+1)
                    # This reverses the segment from i+1 to j
                    delta = (dist_matrix[node_i, node_j] + dist_matrix[node_next_i, node_next_j]) - \
                            (d_i_next + dist_matrix[node_j, node_next_j])
                    
                    if delta < -1e-9:
                        # Reverse segment from i+1 to j
                        start, end = (i + 1) % n, j
                        if start <= end:
                            tour[start:end+1] = tour[start:end+1][::-1]
                            # Update positions for the reversed segment
                            for k in range(start, end + 1):
                                pos[tour[k]] = k
                        else:
                            # Wrap around case: reverse from start to end (via end of list)
                            seg = np.concatenate((tour[start:], tour[:end+1]))[::-1]
                            split = n - start
                            tour[start:] = seg[:split]
                            tour[:end+1] = seg[split:]
                            # Update positions
                            for k in range(start, n): pos[tour[k]] = k
                            for k in range(0, end + 1): pos[tour[k]] = k
                        
                        tour_len += delta
                        dlb[node_i] = dlb[node_next_i] = dlb[node_j] = dlb[node_next_j] = False
                        found_improvement = True
                        improved = True
                        # Update current edge info
                        node_next_i = tour[(i + 1) % n]
                        d_i_next = dist_matrix[node_i, node_next_i]
                
                if not found_improvement:
                    dlb[node_i] = True
                
                if time.time() - start_time > time_limit * 0.95:
                    return tour, tour_len
        return tour, tour_len

    def double_bridge(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = p
        return np.concatenate((tour[:i], tour[k:], tour[j:k], tour[i:j]))

    # Initial solution
    best_tour = np.array(nearest_neighbor())
    best_len = get_tour_length(best_tour)
    best_tour, best_len = fast_two_opt(best_tour, best_len)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        curr_tour = double_bridge(best_tour)
        curr_len = get_tour_length(curr_tour)
        curr_tour, curr_len = fast_two_opt(curr_tour, curr_len)
        
        if curr_len < best_len:
            best_tour, best_len = curr_tour, curr_len
            
    return best_tour.tolist()
