import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(((coords[:, np.newaxis, :] - coords[np.newaxis, :, :]) ** 2).sum(axis=-1))
    
    # Precompute nearest neighbors to restrict search space
    k_neighbors = min(n - 1, 30)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        return dist_matrix[tour, np.roll(tour, -1)].sum()

    def nearest_neighbor():
        visited = np.zeros(n, dtype=bool)
        tour = np.zeros(n, dtype=int)
        curr = 0
        tour[0] = curr
        visited[curr] = True
        for i in range(1, n):
            dists = dist_matrix[curr]
            masked_dists = np.where(visited, np.inf, dists)
            next_node = np.argmin(masked_dists)
            tour[i] = next_node
            visited[next_node] = True
            curr = next_node
        return tour

    def local_search_2_5opt(tour, pos, dlb, limit):
        improved_overall = False
        while time.time() < limit:
            improved_in_pass = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                u_prev_idx = (i - 1 + n) % n
                t = tour[u_prev_idx]
                
                found_improvement = False
                
                # Try 2-opt moves
                dist_uv = dist_matrix[u, v]
                for w in neighbors[u]:
                    w_idx = pos[w]
                    x_idx = (w_idx + 1) % n
                    x = tour[x_idx]
                    
                    if x == u or w == v:
                        continue
                        
                    if dist_matrix[u, w] + dist_matrix[v, x] < dist_uv + dist_matrix[w, x] - 1e-9:
                        if u_next_idx < w_idx:
                            tour[u_next_idx:w_idx+1] = tour[u_next_idx:w_idx+1][::-1]
                            pos[tour[u_next_idx:w_idx+1]] = np.arange(u_next_idx, w_idx + 1)
                        else:
                            seg_len = (w_idx - u_next_idx + n) % n + 1
                            indices = (np.arange(u_next_idx, u_next_idx + seg_len)) % n
                            tour[indices] = tour[indices][::-1]
                            pos[tour[indices]] = indices
                        
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        found_improvement = True
                        break

                # Try Node Relocation (2.5-opt) if 2-opt didn't find anything
                if not found_improvement:
                    # Try to relocate node 'u' between 'w' and 'x'
                    dist_tu_uv = dist_matrix[t, u] + dist_matrix[u, v]
                    dist_tv = dist_matrix[t, v]
                    for w in neighbors[u]:
                        w_idx = pos[w]
                        x_idx = (w_idx + 1) % n
                        x = tour[x_idx]
                        if w == u or x == u or w == t: continue
                        
                        gain = (dist_tu_uv + dist_matrix[w, x]) - (dist_tv + dist_matrix[w, u] + dist_matrix[u, x])
                        if gain > 1e-9:
                            # Relocate u: remove from i, insert after w_idx
                            node_u = tour[i]
                            if i < w_idx:
                                tour[i:w_idx] = tour[i+1:w_idx+1]
                                tour[w_idx] = node_u
                                pos[tour[i:w_idx+1]] = np.arange(i, w_idx + 1)
                            else:
                                tour[w_idx+2:i+1] = tour[w_idx+1:i]
                                tour[w_idx+1] = node_u
                                pos[tour[w_idx+1:i+1]] = np.arange(w_idx+1, i + 1)
                            
                            dlb[t] = dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                            found_improvement = True
                            break
                
                if found_improvement:
                    improved_in_pass = True
                    improved_overall = True
                else:
                    dlb[u] = True
            
            if not improved_in_pass:
                break
        return improved_overall

    def double_bridge_kick(tour):
        if n < 8: return np.roll(tour, np.random.randint(n))
        idx = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = idx
        return np.concatenate((tour[:a], tour[c:d], tour[b:c], tour[a:b], tour[d:]))

    current_tour = nearest_neighbor()
    pos = np.zeros(n, dtype=int)
    pos[current_tour] = np.arange(n)
    dlb = np.zeros(n, dtype=bool)
    
    local_search_2_5opt(current_tour, pos, dlb, start_time + time_limit * 0.4)
    
    best_tour = current_tour.copy()
    best_len = get_tour_length(best_tour)
    
    limit = start_time + time_limit - 0.04
    while time.time() < limit:
        kicked_tour = double_bridge_kick(current_tour)
        kicked_pos = np.zeros(n, dtype=int)
        kicked_pos[kicked_tour] = np.arange(n)
        kicked_dlb = np.zeros(n, dtype=bool)
        
        local_search_2_5opt(kicked_tour, kicked_pos, kicked_dlb, limit)
        kicked_len = get_tour_length(kicked_tour)
        
        if kicked_len < best_len:
            best_tour = kicked_tour.copy()
            best_len = kicked_len
            current_tour = kicked_tour.copy()
        elif kicked_len < get_tour_length(current_tour) * 1.0005 or np.random.random() < 0.01:
            current_tour = kicked_tour.copy()
            
    return best_tour.tolist()
