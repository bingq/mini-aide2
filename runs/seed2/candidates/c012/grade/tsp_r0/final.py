import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))
    if n == 3:
        return [0, 1, 2]

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))
    
    # Precompute neighbor lists (top K nearest neighbors)
    # K=25 is a good balance for N=300
    K = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        visited = [False] * n
        tour = [0] * n
        visited[0] = True
        curr = 0
        for i in range(1, n):
            best_dist = 1e18
            next_node = -1
            dists = dist_matrix[curr]
            for j in range(n):
                if not visited[j] and dists[j] < best_dist:
                    best_dist = dists[j]
                    next_node = j
            tour[i] = next_node
            visited[next_node] = True
            curr = next_node
        return tour

    def local_search(tour, current_len):
        pos = [0] * n
        for i in range(n):
            pos[tour[i]] = i
            
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                node_improved = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # 2-opt cost delta
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Reverse segment between u_next and v
                        idx1, idx2 = u_next_idx, v_idx
                        if idx1 < idx2:
                            tour[idx1:idx2+1] = tour[idx1:idx2+1][::-1]
                            # Update positions for reversed segment
                            for k in range(idx1, idx2 + 1):
                                pos[tour[k]] = k
                        else:
                            # Wrap around reversal
                            size = (idx2 - idx1 + n) % n + 1
                            for k in range(size // 2):
                                a, b = (idx1 + k) % n, (idx2 - k + n) % n
                                tour[a], tour[b] = tour[b], tour[a]
                            # Update positions for all (simpler for wrap)
                            for k in range(n):
                                pos[tour[k]] = k
                        
                        current_len += delta
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        node_improved = True
                        improved = True
                        u_next = tour[u_next_idx]
                        dist_u_unext = dist_matrix[u, u_next]
                
                if not node_improved:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.8:
                break
        return tour, current_len

    def double_bridge_perturb(tour):
        idx = sorted(random.sample(range(n), 4))
        a, b, c, d = idx
        # Segments: [0:a], [a+1:b], [b+1:c], [c+1:d], [d+1:]
        return tour[:a+1] + tour[c+1:d+1] + tour[b+1:c+1] + tour[a+1:b+1] + tour[d+1:]

    # Initial Solution
    best_tour = nearest_neighbor()
    best_len = get_tour_length(best_tour)
    best_tour, best_len = local_search(best_tour, best_len)
    
    curr_tour, curr_len = list(best_tour), best_len
    
    # Temperature for Metropolis acceptance
    T = 0.01 

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.95:
        # Perturb
        perturbed_tour = double_bridge_perturb(curr_tour)
        p_len = get_tour_length(perturbed_tour)
        
        # Local Search
        new_tour, new_len = local_search(perturbed_tour, p_len)
        
        # Acceptance Criterion (Metropolis)
        if new_len < curr_len or random.random() < np.exp((curr_len - new_len) / T):
            curr_tour, curr_len = new_tour, new_len
            if curr_len < best_len:
                best_tour, best_len = list(curr_tour), curr_len
        
        # Slightly cool the temperature
        T *= 0.99

    return best_tour
