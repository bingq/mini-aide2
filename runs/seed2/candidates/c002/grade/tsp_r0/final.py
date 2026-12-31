import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_sq = np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1)
    dist = np.sqrt(dist_sq)

    # Precompute nearest neighbors (top K)
    K = min(n - 1, 30)
    neighbors = np.argsort(dist, axis=1)[:, 1:K+1]

    def get_nn_tour(start_node):
        tour = [start_node]
        unvisited = np.ones(n, dtype=bool)
        unvisited[start_node] = False
        curr = start_node
        for _ in range(n - 1):
            dists_from_curr = dist[curr]
            best_d = float('inf')
            nxt = -1
            # Search only unvisited nodes
            for i in range(n):
                if unvisited[i] and dists_from_curr[i] < best_d:
                    best_d = dists_from_curr[i]
                    nxt = i
            tour.append(nxt)
            unvisited[nxt] = False
            curr = nxt
        return np.array(tour)

    def get_tour_length(tour):
        return dist[tour[:-1], tour[1:]].sum() + dist[tour[-1], tour[0]]

    def fast_2opt(tour, pos, limit_time):
        dlb = np.zeros(n, dtype=bool)
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > limit_time:
                    return tour
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist[u, u_next]
                
                found_improvement_for_u = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # 2-opt move: replace (u, u_next) and (v, v_next) with (u, v) and (u_next, v_next)
                    delta = (dist[u, v] + dist[u_next, v_next]) - (d_u_unext + dist[v, v_next])
                    
                    if delta < -1e-9:
                        # Standardize indices so i < j
                        idx1, idx2 = i, v_idx
                        if idx1 > idx2:
                            idx1, idx2 = idx2, idx1
                        
                        # Reverse segment tour[idx1+1 : idx2+1]
                        tour[idx1+1 : idx2+1] = tour[idx1+1 : idx2+1][::-1]
                        
                        # Update positions and DLB
                        for k in range(idx1 + 1, idx2 + 1):
                            node = tour[k]
                            pos[node] = k
                        
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = True
                        found_improvement_for_u = True
                        break
                
                if not found_improvement_for_u:
                    dlb[u] = True
        return tour

    def double_bridge_kick(tour):
        a, b, c = sorted(np.random.choice(range(1, n), 3, replace=False))
        return np.concatenate((tour[0:a], tour[c:], tour[b:c], tour[a:b]))

    # Initial solution: Try a few NN starts
    best_tour = None
    best_len = float('inf')
    for start_node in range(0, n, n // 5):
        current_nn = get_nn_tour(start_node)
        p = np.zeros(n, dtype=int)
        for i, node in enumerate(current_nn): p[node] = i
        current_nn = fast_2opt(current_nn, p, start_time + 0.1)
        current_len = get_tour_length(current_nn)
        if current_len < best_len:
            best_len = current_len
            best_tour = current_nn

    current_tour = best_tour.copy()
    pos = np.zeros(n, dtype=int)
    for i, node in enumerate(current_tour): pos[node] = i
    
    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        kicked_tour = double_bridge_kick(current_tour)
        kicked_pos = np.zeros(n, dtype=int)
        for i, node in enumerate(kicked_tour): kicked_pos[node] = i
        
        new_tour = fast_2opt(kicked_tour, kicked_pos, start_time + time_limit * 0.95)
        new_len = get_tour_length(new_tour)
        
        if new_len < best_len:
            best_len = new_len
            best_tour = new_tour.copy()
            current_tour = new_tour.copy()
        elif new_len < best_len * 1.02: # Tighter acceptance
            current_tour = new_tour.copy()

    return best_tour.tolist()
