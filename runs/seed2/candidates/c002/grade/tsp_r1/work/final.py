import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 4:
        return list(range(n))

    # Precompute distance matrix
    dist_mat = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))
    
    # Precompute nearest neighbors for pruning
    k_neighbors = min(n - 1, 40)
    neighbors = np.argsort(dist_mat, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_mat[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_dist = 1e18
            next_node = -1
            for i in range(n):
                if not visited[i]:
                    d = dist_mat[curr, i]
                    if d < best_dist:
                        best_dist = d
                        next_node = i
            tour.append(next_node)
            visited[next_node] = True
        return tour

    def local_search_2_5_opt(tour):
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
                
                # 2-opt
                for w in neighbors[u]:
                    j = pos[w]
                    x_idx = (j + 1) % n
                    x = tour[x_idx]
                    if w == v or x == u:
                        continue
                    
                    if dist_mat[u, w] + dist_mat[v, x] < dist_mat[u, v] + dist_mat[w, x] - 1e-9:
                        # Reverse segment between v and w
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            # Wrap around: reverse [v...end] + [start...w]
                            # For simplicity in Python, we can just rotate or handle it
                            tour = tour[v_idx:] + tour[:v_idx]
                            new_j = (j - v_idx) % n
                            tour[:new_j+1] = tour[:new_j+1][::-1]
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        node_improved = improved = True
                        break
                
                if node_improved: continue

                # Node reinsertion (1-shift)
                prev_u = tour[(i - 1) % n]
                next_u = tour[(i + 1) % n]
                gain = dist_mat[prev_u, u] + dist_mat[u, next_u] - dist_mat[prev_u, next_u]
                
                for w in neighbors[u]:
                    j = pos[w]
                    v1, v2 = tour[j], tour[(j + 1) % n]
                    if v1 == prev_u or v1 == u: continue
                    
                    if dist_mat[v1, u] + dist_mat[u, v2] - dist_mat[v1, v2] < gain - 1e-9:
                        node = tour.pop(i)
                        new_pos_v1 = pos[v1]
                        # If we removed an element before the insertion point, adjust index
                        insert_idx = (new_pos_v1 + 1) if i > new_pos_v1 else new_pos_v1
                        tour.insert(insert_idx % n, node)
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[prev_u] = dlb[next_u] = dlb[v1] = dlb[v2] = False
                        node_improved = improved = True
                        break
                
                if not node_improved:
                    dlb[u] = True
        return tour

    def double_bridge_perturb(tour):
        a, b, c = sorted(np.random.choice(range(1, n), 3, replace=False))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    best_tour = nearest_neighbor()
    best_tour = local_search_2_5_opt(best_tour)
    best_len = get_tour_length(best_tour)

    while time.time() - start_time < time_limit - 0.1:
        perturbed = double_bridge_perturb(best_tour)
        candidate = local_search_2_5_opt(perturbed)
        candidate_len = get_tour_length(candidate)
        
        if candidate_len < best_len:
            best_tour = candidate
            best_len = candidate_len
        elif candidate_len < best_len * 1.001 and np.random.random() < 0.05:
            best_tour = candidate
            best_len = candidate_len

    return best_tour
