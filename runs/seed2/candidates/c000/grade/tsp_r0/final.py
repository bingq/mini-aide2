import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))
    
    # Precompute candidate lists (nearest neighbors)
    k_neighbors = min(n - 1, 30)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        return dist_matrix[tour[:-1], tour[1:]].sum() + dist_matrix[tour[-1], tour[0]]

    def get_nn_tour():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            dists = dist_matrix[curr]
            best_dist = float('inf')
            next_node = -1
            for j in range(n):
                if not visited[j]:
                    if dists[j] < best_dist:
                        best_dist = dists[j]
                        next_node = j
            tour.append(next_node)
            visited[next_node] = True
        return np.array(tour)

    def two_opt(tour, pos, dlb, deadline):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if dlb[tour[i]]:
                    continue
                
                node_i = tour[i]
                idx_i_next = (i + 1) % n
                node_i_next = tour[idx_i_next]
                dist_i_next = dist_matrix[node_i, node_i_next]
                
                node_improved = False
                for node_j in candidates[node_i]:
                    dist_ij = dist_matrix[node_i, node_j]
                    if dist_ij >= dist_i_next:
                        continue
                    
                    j = pos[node_j]
                    idx_j_next = (j + 1) % n
                    node_j_next = tour[idx_j_next]
                    
                    if node_j == node_i_next or node_j_next == node_i:
                        continue
                    
                    # 2-opt move: edges (i, i+1) and (j, j+1) -> (i, j) and (i+1, j+1)
                    delta = (dist_ij + dist_matrix[node_i_next, node_j_next]) - \
                            (dist_i_next + dist_matrix[node_j, node_j_next])
                    
                    if delta < -1e-9:
                        if i < j:
                            a, b = i + 1, j
                        else:
                            a, b = j + 1, i
                        
                        tour[a:b+1] = tour[a:b+1][::-1]
                        pos[tour[a:b+1]] = np.arange(a, b + 1)
                        
                        dlb[node_i] = dlb[node_i_next] = dlb[node_j] = dlb[node_j_next] = False
                        improved = True
                        node_improved = True
                        dist_i_next = dist_matrix[node_i, tour[(i + 1) % n]]
                
                if not node_improved:
                    dlb[node_i] = True
                
                if time.time() > deadline:
                    return tour
        return tour

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        new_tour = np.concatenate((tour[:p[0]], tour[p[2]:], tour[p[1]:p[2]], tour[p[0]:p[1]]))
        new_pos = np.empty(n, dtype=int)
        new_pos[new_tour] = np.arange(n)
        return new_tour, new_pos

    # Initial solution
    deadline = start_time + time_limit * 0.95
    best_tour = get_nn_tour()
    pos = np.empty(n, dtype=int)
    pos[best_tour] = np.arange(n)
    dlb = np.zeros(n, dtype=bool)
    
    best_tour = two_opt(best_tour, pos, dlb, deadline)
    best_len = get_tour_length(best_tour)
    
    curr_tour, curr_pos, curr_len = np.copy(best_tour), np.copy(pos), best_len
    
    # Temperature for a very simple SA acceptance
    T = best_len * 0.01

    while time.time() < deadline:
        kicked_tour, kicked_pos = double_bridge_kick(curr_tour)
        dlb = np.zeros(n, dtype=bool)
        new_tour = two_opt(kicked_tour, kicked_pos, dlb, deadline)
        new_len = get_tour_length(new_tour)
        
        if new_len < curr_len or np.random.random() < np.exp((curr_len - new_len) / T):
            curr_tour, curr_pos, curr_len = new_tour, kicked_pos, new_len
            if curr_len < best_len:
                best_tour, best_len = np.copy(curr_tour), curr_len
        
        T *= 0.99 # Cool down

    return best_tour.tolist()
