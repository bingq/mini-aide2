import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=2))
    
    # Precompute top K neighbors for each node to prune search
    K = min(n - 1, 20)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            dists = dist_matrix[curr]
            best_dist = float('inf')
            next_node = -1
            for j in range(n):
                if not visited[j] and dists[j] < best_dist:
                    best_dist = dists[j]
                    next_node = j
            tour.append(next_node)
            visited[next_node] = True
        return tour

    def local_search(tour, current_len):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                v_idx = (i + 1) % n
                v = tour[v_idx]
                
                # 2-opt moves
                for x in neighbors[u]:
                    xi = pos[x]
                    yi = (xi + 1) % n
                    y = tour[yi]
                    
                    if x == u or x == v or y == u or y == v:
                        continue
                    
                    # Check 2-opt: replace (u,v) and (x,y) with (u,x) and (v,y)
                    delta = (dist_matrix[u, x] + dist_matrix[v, y]) - \
                            (dist_matrix[u, v] + dist_matrix[x, y])
                    
                    if delta < -1e-7:
                        a, b = v_idx, xi
                        if a <= b:
                            tour[a:b+1] = tour[a:b+1][::-1]
                        else:
                            part = (tour[a:] + tour[:b+1])[::-1]
                            tour[a:] = part[:n-a]
                            tour[:b+1] = part[n-a:]
                        
                        for idx in range(n): pos[tour[idx]] = idx
                        current_len += delta
                        node_improved = True
                        dlb[u] = dlb[v] = dlb[x] = dlb[y] = False
                        break
                
                # Or-opt (relocate segment of length 1)
                if not node_improved:
                    prev_u_idx = (i - 1) % n
                    prev_u = tour[prev_u_idx]
                    removal_gain = dist_matrix[prev_u, v] - (dist_matrix[prev_u, u] + dist_matrix[u, v])
                    
                    for x in neighbors[u]:
                        if x == u or x == prev_u or x == v: continue
                        xi = pos[x]
                        yi = (xi + 1) % n
                        y = tour[yi]
                        
                        insertion_cost = (dist_matrix[x, u] + dist_matrix[u, y]) - dist_matrix[x, y]
                        if removal_gain + insertion_cost < -1e-7:
                            node = tour.pop(i)
                            new_pos = pos[x]
                            if i < new_pos:
                                tour.insert(new_pos, node)
                            else:
                                tour.insert((new_pos + 1) % n, node)
                            
                            for idx in range(n): pos[tour[idx]] = idx
                            current_len += (removal_gain + insertion_cost)
                            node_improved = True
                            dlb[u] = dlb[prev_u] = dlb[v] = dlb[x] = dlb[y] = False
                            break
                
                if node_improved:
                    improved = True
                else:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.8:
                break
        return tour, current_len

    def double_bridge_kick(tour):
        n_t = len(tour)
        idx = sorted(np.random.choice(range(n_t), 4, replace=False))
        a, b, c, d = idx
        return tour[a:b] + tour[c:d] + tour[b:c] + tour[d:] + tour[:a]

    # Initial solution
    best_tour = nearest_neighbor()
    best_len = get_tour_length(best_tour)
    best_tour, best_len = local_search(best_tour, best_len)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        new_tour = double_bridge_kick(list(best_tour))
        new_len = get_tour_length(new_tour)
        new_tour, new_len = local_search(new_tour, new_len)
        
        if new_len < best_len:
            best_tour = new_tour
            best_len = new_len

    return best_tour
