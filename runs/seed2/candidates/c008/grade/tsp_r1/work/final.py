import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))
    
    # Precompute candidate lists (25 nearest neighbors for each city)
    k_neighbors = min(n - 1, 25)
    candidates = np.argsort(dist, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(t):
        length = 0.0
        for i in range(n):
            length += dist[t[i], t[(i + 1) % n]]
        return length

    # Initial tour: Nearest Neighbor
    def get_nn_tour():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_d = 1e18
            next_node = -1
            for j in range(n):
                if not visited[j] and dist[curr, j] < best_d:
                    best_d = dist[curr, j]
                    next_node = j
            tour.append(next_node)
            visited[next_node] = True
        return tour

    def local_search(tour, length):
        # pos[node] = index of node in tour
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        dlb = [False] * n
        modified = True
        
        while modified:
            modified = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                improved_u = False
                u_idx = i
                u_prev = tour[(u_idx - 1) % n]
                u_next = tour[(u_idx + 1) % n]
                
                for v in candidates[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_prev or v == u_next:
                        continue
                    
                    # 1. Standard 2-opt swap
                    # Edges: (u, u_next) and (v, v_next) -> (u, v) and (u_next, v_next)
                    d_curr = dist[u, u_next] + dist[v, v_next]
                    d_new = dist[u, v] + dist[u_next, v_next]
                    if d_new < d_curr - 1e-9:
                        # Reverse segment between u_next and v
                        a, b = (u_idx + 1) % n, v_idx
                        if a < b:
                            tour[a:b+1] = tour[a:b+1][::-1]
                        else:
                            seg = (tour[a:] + tour[:b+1])[::-1]
                            tour[a:] = seg[:n-a]
                            tour[:b+1] = seg[n-a:]
                        # Update positions
                        for idx in range(n): pos[tour[idx]] = idx
                        length -= (d_curr - d_new)
                        improved_u = True
                        break

                    # 2. 1-node shift (Or-opt 1)
                    # Move u to between v and v_next
                    d_curr = dist[u_prev, u] + dist[u, u_next] + dist[v, v_next]
                    d_new = dist[u_prev, u_next] + dist[v, u] + dist[u, v_next]
                    if d_new < d_curr - 1e-9:
                        node = tour.pop(u_idx)
                        # Re-calculate v_idx after pop
                        v_idx = tour.index(v)
                        tour.insert((v_idx + 1) % n, node)
                        for idx in range(n): pos[tour[idx]] = idx
                        length -= (d_curr - d_new)
                        improved_u = True
                        break
                
                if improved_u:
                    dlb[u] = dlb[u_prev] = dlb[u_next] = False
                    modified = True
                else:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.8:
                break
        return tour, length

    def double_bridge_perturb(tour):
        # 4-opt move that is not reducible to 2-opt
        n_t = len(tour)
        idx = sorted(np.random.choice(range(n_t), 4, replace=False))
        a, b, c, d = idx
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    current_tour = get_nn_tour()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = local_search(current_tour, current_len)
    
    best_tour = list(current_tour)
    best_len = current_len
    
    # ILS Loop with Simulated Annealing acceptance
    temp = 0.01
    cooling = 0.995
    
    while time.time() - start_time < time_limit * 0.92:
        new_tour = double_bridge_perturb(current_tour)
        new_len = get_tour_length(new_tour)
        new_tour, new_len = local_search(new_tour, new_len)
        
        if new_len < current_len:
            current_tour, current_len = new_tour, new_len
            if current_len < best_len:
                best_tour, best_len = list(current_tour), current_len
        else:
            # Acceptance probability
            if np.random.random() < np.exp((current_len - new_len) / temp):
                current_tour, current_len = new_tour, new_len
        
        temp *= cooling

    return best_tour
