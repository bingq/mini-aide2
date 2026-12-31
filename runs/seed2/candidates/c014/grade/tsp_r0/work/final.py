import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))
    
    # Precompute nearest neighbors for candidate moves
    K = min(n - 1, 30)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i-1], tour[i]]
        return length

    def get_nn_tour():
        curr = np.random.randint(n)
        tour = [curr]
        visited = [False] * n
        visited[curr] = True
        for _ in range(n - 1):
            dists = dist_matrix[curr]
            best_d = float('inf')
            next_node = -1
            for i in range(n):
                if not visited[i] and dists[i] < best_d:
                    best_d = dists[i]
                    next_node = i
            tour.append(next_node)
            visited[next_node] = True
            curr = next_node
        return np.array(tour)

    def local_search_2_5opt(tour, pos, dlb):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                u_prev_idx = (i - 1) % n
                t = tour[u_prev_idx]
                
                found_improvement = False
                
                # 1. Node Insertion (Relocate u)
                dist_tuv = dist_matrix[t, u] + dist_matrix[u, v]
                dist_tv = dist_matrix[t, v]
                for w in neighbors[u]:
                    wi = pos[w]
                    xi = (wi + 1) % n
                    x = tour[xi]
                    if x == u or w == u or w == t or w == v:
                        continue
                    
                    gain = (dist_tuv + dist_matrix[w, x]) - (dist_tv + dist_matrix[w, u] + dist_matrix[u, x])
                    if gain > 1e-7:
                        if i < wi:
                            tour[i:wi] = tour[i+1:wi+1]
                            tour[wi] = u
                        else:
                            tour[wi+2:i+1] = tour[wi+1:i]
                            tour[wi+1] = u
                        
                        for k in range(min(i, wi), max(i, wi) + 1):
                            pos[tour[k]] = k
                        dlb[t] = dlb[v] = dlb[w] = dlb[x] = False
                        found_improvement = True
                        improved = True
                        break
                
                if found_improvement: continue

                # 2. Standard 2-opt
                dist_uv = dist_matrix[u, v]
                for w in neighbors[u]:
                    wi = pos[w]
                    xi = (wi + 1) % n
                    x = tour[xi]
                    if x == u or x == v:
                        continue
                    
                    if dist_matrix[u, w] + dist_matrix[v, x] < dist_uv + dist_matrix[w, x]:
                        if u_next_idx < wi:
                            tour[u_next_idx : wi + 1] = tour[u_next_idx : wi + 1][::-1]
                        else:
                            # Handle wrap-around reversal
                            idx_start, idx_end = u_next_idx, wi
                            segment_len = (n - idx_start) + (idx_end + 1)
                            indices = [(idx_start + k) % n for k in range(segment_len)]
                            tour[indices] = tour[indices][::-1]
                        
                        for k in range(n):
                            pos[tour[k]] = k
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        found_improvement = True
                        improved = True
                        break
                
                if not found_improvement:
                    dlb[u] = True
                
                if time.time() - start_time > time_limit * 0.95:
                    return tour
        return tour

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = p[0], p[1], p[2], p[3]
        new_tour = np.concatenate([tour[:a+1], tour[c+1:d+1], tour[b+1:c+1], tour[a+1:b+1], tour[d+1:]])
        return new_tour, [tour[a], tour[b], tour[c], tour[d]]

    # Initial Solution
    best_tour = get_nn_tour()
    pos = np.zeros(n, dtype=int)
    for i in range(n): pos[best_tour[i]] = i
    dlb = np.zeros(n, dtype=bool)
    best_tour = local_search_2_5opt(best_tour, pos, dlb)
    best_len = get_tour_length(best_tour)
    
    curr_tour = best_tour.copy()
    curr_len = best_len
    
    # ILS Loop
    temp = best_len * 0.02 / n
    while time.time() - start_time < time_limit * 0.95:
        kicked_tour, changed_nodes = double_bridge_kick(curr_tour)
        kicked_pos = np.zeros(n, dtype=int)
        for i in range(n): kicked_pos[kicked_tour[i]] = i
        
        refined_dlb = np.ones(n, dtype=bool)
        for node in changed_nodes:
            refined_dlb[node] = False
            # Also wake up neighbors of changed edges
            for neighbor in neighbors[node][:5]:
                refined_dlb[neighbor] = False
                
        refined_tour = local_search_2_5opt(kicked_tour, kicked_pos, refined_dlb)
        refined_len = get_tour_length(refined_tour)
        
        if refined_len < curr_len + 1e-7:
            curr_tour = refined_tour.copy()
            curr_len = refined_len
            if curr_len < best_len:
                best_tour = curr_tour.copy()
                best_len = curr_len
        elif np.random.random() < np.exp((curr_len - refined_len) / temp):
            curr_tour = refined_tour.copy()
            curr_len = refined_len
        
        temp *= 0.99
        if np.random.random() < 0.02:
            curr_tour = best_tour.copy()
            curr_len = best_len

    return best_tour.tolist()
