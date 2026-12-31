import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)

    # Precompute neighbor list (top K nearest neighbors)
    K = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def get_nn_tour():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_next = -1
            best_dist = float('inf')
            # For speed in initialization, just check all
            for i in range(n):
                if not visited[i]:
                    d = dist_matrix[curr, i]
                    if d < best_dist:
                        best_dist = d
                        best_next = i
            tour.append(best_next)
            visited[best_next] = True
        return tour

    def local_search(tour, length, limit):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > limit:
                    return tour, length
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                u_prev = tour[(i - 1) % n]
                dist_u_unext = dist_matrix[u, u_next]
                
                found_improvement = False
                
                # 1. Try 2-opt moves using neighbor list
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v == u_prev:
                        continue
                        
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Perform 2-opt swap
                        idx1, idx2 = (i + 1), v_idx
                        if idx1 <= idx2:
                            tour[idx1 : idx2 + 1] = tour[idx1 : idx2 + 1][::-1]
                        else:
                            part = tour[idx1:] + tour[:idx2 + 1]
                            part = part[::-1]
                            split = n - idx1
                            tour[idx1:] = part[:split]
                            tour[:idx2 + 1] = part[split:]
                        
                        for k in range(n): pos[tour[k]] = k
                        length += delta
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_improvement = True
                        break
                
                if found_improvement:
                    improved = True
                    continue

                # 2. Try Node Insertion (Or-opt length 1)
                # Move u to be between v and v_next
                dist_uprev_u = dist_matrix[u_prev, u]
                dist_uprev_unext = dist_matrix[u_prev, u_next]
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u or v == u_prev:
                        continue
                    
                    delta = (dist_uprev_unext + dist_matrix[v, u] + dist_matrix[u, v_next]) - \
                            (dist_uprev_u + dist_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Remove u and insert after v
                        node_u = tour.pop(i)
                        new_v_idx = pos[v] # pos might have shifted
                        # Re-calculate v_idx after pop
                        actual_v_idx = -1
                        for idx, node in enumerate(tour):
                            if node == v:
                                actual_v_idx = idx
                                break
                        tour.insert((actual_v_idx + 1) % len(tour) if actual_v_idx != -1 else 0, node_u)
                        
                        for k in range(n): pos[tour[k]] = k
                        length += delta
                        dlb[u] = dlb[u_prev] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_improvement = True
                        break
                
                if found_improvement:
                    improved = True
                else:
                    dlb[u] = True
                    
        return tour, length

    def double_bridge_perturb(tour):
        a, b, c = sorted(np.random.choice(range(1, n-1), 3, replace=False))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial Solution
    current_tour = get_nn_tour()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = local_search(current_tour, current_len, start_time + 0.4)
    
    best_tour = list(current_tour)
    best_len = current_len

    # ILS Loop
    while time.time() - start_time < 0.9:
        perturbed_tour = double_bridge_perturb(best_tour)
        p_len = get_tour_length(perturbed_tour)
        new_tour, new_len = local_search(perturbed_tour, p_len, start_time + 0.95)
        
        if new_len < best_len:
            best_len = new_len
            best_tour = list(new_tour)
            
    return best_tour
