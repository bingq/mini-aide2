import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist = np.linalg.norm(points[:, np.newaxis] - points[np.newaxis, :], axis=2)
    
    # Candidate list: nearest 25 neighbors for each node
    k_cand = min(n - 1, 25)
    candidates = np.argsort(dist, axis=1)[:, 1:k_cand+1]

    def get_tour_length(tour):
        return dist[tour[:-1], tour[1:]].sum() + dist[tour[-1], tour[0]]

    def local_search(tour, pos, dlb, end_time):
        improved_overall = False
        while time.time() < end_time:
            improved = False
            for i in range(n):
                if dlb[i]:
                    continue
                
                u = tour[i]
                u_idx = i
                u_next_idx = (i + 1) % n
                u_prev_idx = (i - 1 + n) % n
                u_next = tour[u_next_idx]
                u_prev = tour[u_prev_idx]
                
                # 1. Try 2-opt moves
                d_u_unext = dist[u, u_next]
                for v in candidates[u]:
                    j = pos[v]
                    v_next_idx = (j + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if i == j or u_next == v or u == v_next:
                        continue
                    
                    if d_u_unext + dist[v, v_next] > dist[u, v] + dist[u_next, v_next] + 1e-9:
                        idx1, idx2 = i, j
                        if idx1 > idx2: idx1, idx2 = idx2, idx1
                        tour[idx1+1 : idx2+1] = tour[idx1+1 : idx2+1][::-1]
                        pos[tour[idx1+1 : idx2+1]] = np.arange(idx1+1, idx2+1)
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = True
                        break
                
                if improved:
                    improved_overall = True
                    continue

                # 2. Try Node Insertion (2.5-opt)
                # Remove u and insert it between v and v_next
                d_removal = dist[u_prev, u] + dist[u, u_next] - dist[u_prev, u_next]
                for v in candidates[u]:
                    j = pos[v]
                    v_next_idx = (j + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u or v_next == u or v == u_prev:
                        continue
                    
                    d_insertion = dist[v, u] + dist[u, v_next] - dist[v, v_next]
                    if d_removal > d_insertion + 1e-9:
                        # Perform insertion
                        node_u = tour[u_idx]
                        if u_idx < j:
                            # Shift left
                            tour[u_idx:j] = tour[u_idx+1:j+1]
                            tour[j] = node_u
                            pos[tour[u_idx:j+1]] = np.arange(u_idx, j+1)
                        else:
                            # Shift right
                            tour[j+2:u_idx+1] = tour[j+1:u_idx]
                            tour[j+1] = node_u
                            pos[tour[j+1:u_idx+1]] = np.arange(j+1, u_idx+1)
                        
                        dlb[u] = dlb[u_prev] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = True
                        break
                
                if not improved:
                    dlb[u] = True
                else:
                    improved_overall = True
            
            if not improved:
                break
        return improved_overall

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        i, j, k = p[0], p[1], p[2]
        return np.concatenate([tour[:i], tour[k:], tour[j:k], tour[i:j]])

    def get_nn_tour():
        start_node = np.random.randint(n)
        visited = np.zeros(n, dtype=bool)
        tour = np.zeros(n, dtype=int)
        tour[0] = start_node
        visited[start_node] = True
        for i in range(1, n):
            curr = tour[i-1]
            next_node = -1
            for neighbor in candidates[curr]:
                if not visited[neighbor]:
                    next_node = neighbor
                    break
            if next_node == -1:
                dists = dist[curr]
                unvisited = np.where(~visited)[0]
                next_node = unvisited[np.argmin(dists[unvisited])]
            tour[i] = next_node
            visited[next_node] = True
        return tour

    best_tour = get_nn_tour()
    pos = np.zeros(n, dtype=int)
    pos[best_tour] = np.arange(n)
    dlb = np.zeros(n, dtype=bool)
    
    local_search(best_tour, pos, dlb, start_time + time_limit * 0.2)
    best_len = get_tour_length(best_tour)

    while time.time() - start_time < time_limit * 0.92:
        current_tour = double_bridge_kick(best_tour)
        pos[current_tour] = np.arange(n)
        dlb.fill(False)
        
        local_search(current_tour, pos, dlb, start_time + time_limit * 0.98)
        current_len = get_tour_length(current_tour)
        
        if current_len < best_len:
            best_len = current_len
            best_tour = np.copy(current_tour)

    return best_tour.tolist()
