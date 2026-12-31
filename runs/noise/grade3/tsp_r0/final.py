import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_mat = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))
    
    # Precompute candidate lists (nearest neighbors)
    k_neighbors = min(n - 1, 25)
    candidates = np.argsort(dist_mat, axis=1)[:, 1:k_neighbors+1]

    def get_nn_tour(start_node):
        tour = np.zeros(n, dtype=int)
        tour[0] = start_node
        visited = [False] * n
        visited[start_node] = True
        curr = start_node
        for i in range(1, n):
            dists = dist_mat[curr]
            best_d = 1e18
            nxt = -1
            for j in range(n):
                if not visited[j] and dists[j] < best_d:
                    best_d = dists[j]
                    nxt = j
            tour[i] = nxt
            visited[nxt] = True
            curr = nxt
        return tour

    def local_search(tour, end_time):
        n = len(tour)
        pos = np.zeros(n, dtype=int)
        for i in range(n):
            pos[tour[i]] = i
        
        dlb = np.zeros(n, dtype=bool)
        improved = True
        while improved:
            improved = False
            if time.time() > end_time:
                break
            
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist_mat[u, u_next]
                
                # 2-opt moves
                for v in candidates[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # Cost of edges (u, u_next) and (v, v_next) vs (u, v) and (u_next, v_next)
                    delta = (dist_mat[u, v] + dist_mat[u_next, v_next]) - (d_u_unext + dist_mat[v, v_next])
                    
                    if delta < -1e-9:
                        # Always reverse the segment between i+1 and v_idx
                        # Ensure i < v_idx to avoid wrap-around logic
                        idx1, idx2 = i, v_idx
                        if idx1 > idx2:
                            idx1, idx2 = idx2, idx1
                        
                        # Reverse tour[idx1+1 : idx2+1]
                        tour[idx1+1 : idx2+1] = tour[idx1+1 : idx2+1][::-1]
                        
                        # Update positions for the reversed segment
                        for k in range(idx1 + 1, idx2 + 1):
                            pos[tour[k]] = k
                            
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        node_improved = improved = True
                        break
                
                if node_improved: continue

                # 2.5-opt (Node insertion)
                u_prev = tour[i-1]
                removal_gain = dist_mat[u_prev, u] + d_u_unext - dist_mat[u_prev, u_next]
                for v in candidates[u]:
                    v_idx = pos[v]
                    v_next = tour[(v_idx + 1) % n]
                    if v == u_prev or v == u or v_next == u: continue
                    
                    insertion_cost = dist_mat[v, u] + dist_mat[u, v_next] - dist_mat[v, v_next]
                    if insertion_cost < removal_gain - 1e-9:
                        node = tour[i]
                        # Relocate node u to be after v
                        if i < v_idx:
                            # [..., u_prev, u, u_next, ..., v, v_next, ...]
                            tour[i:v_idx] = tour[i+1:v_idx+1]
                            tour[v_idx] = node
                        else:
                            # [..., v, v_next, ..., u_prev, u, u_next, ...]
                            tour[v_idx+2:i+1] = tour[v_idx+1:i]
                            tour[v_idx+1] = node
                        
                        for k in range(min(i, v_idx), max(i, v_idx) + 1):
                            pos[tour[k]] = k
                        dlb[u_prev] = dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        node_improved = improved = True
                        break
                
                if not node_improved:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        n = len(tour)
        cuts = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = cuts[0], cuts[1], cuts[2]
        return np.concatenate((tour[:a], tour[c:], tour[b:c], tour[a:b]))

    # Initial solution
    best_tour = get_nn_tour(0)
    best_tour = local_search(best_tour, start_time + time_limit * 0.4)
    best_len = sum(dist_mat[best_tour[i], best_tour[(i+1)%n]] for i in range(n))

    # Iterated Local Search
    end_search_time = start_time + time_limit * 0.95
    while time.time() < end_search_time:
        kicked_tour = double_bridge_kick(best_tour.copy())
        refined_tour = local_search(kicked_tour, end_search_time)
        
        curr_len = sum(dist_mat[refined_tour[i], refined_tour[(i+1)%n]] for i in range(n))
        if curr_len < best_len:
            best_tour = refined_tour
            best_len = curr_len

    return [int(x) for x in best_tour]
