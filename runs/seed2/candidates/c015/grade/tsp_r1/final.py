import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    dist_mat = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))
    
    # Precompute candidate lists (20 nearest neighbors)
    k_neighbors = min(n - 1, 20)
    candidate_lists = np.argsort(dist_mat, axis=1)[:, 1:k_neighbors+1]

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
            # Use a simple search for the next nearest unvisited node
            for j in range(n):
                if not visited[j]:
                    d = dist_mat[curr, j]
                    if d < best_dist:
                        best_dist = d
                        next_node = j
            tour.append(next_node)
            visited[next_node] = True
        return tour

    def fast_two_opt(tour, current_len):
        dlb = [False] * n
        pos = [0] * n
        for i in range(n):
            pos[tour[i]] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_mat[u, u_next]
                
                found_improvement = False
                # Check candidate neighbors for u
                for v in candidate_lists[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v == u:
                        continue
                    
                    # 2-opt swap: replace (u, u_next) and (v, v_next) with (u, v) and (u_next, v_next)
                    # This reverses the segment between u_next and v
                    delta = (dist_mat[u, v] + dist_mat[u_next, v_next]) - \
                            (dist_u_unext + dist_mat[v, v_next])
                    
                    if delta < -1e-9:
                        # Perform the swap
                        if i < v_idx:
                            tour[i+1:v_idx+1] = tour[i+1:v_idx+1][::-1]
                        else:
                            # Wrap around case
                            part = tour[i+1:] + tour[:v_idx+1]
                            part = part[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:v_idx+1] = part[split:]
                        
                        # Update positions for the reversed segment
                        for k in range(n):
                            pos[tour[k]] = k
                            
                        current_len += delta
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        improved = True
                        found_improvement = True
                        break
                
                if not found_improvement:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.85:
                break
        return tour, current_len

    def double_bridge_perturb(tour):
        # Standard 4-segment swap (Double Bridge)
        n_t = len(tour)
        cuts = sorted(np.random.choice(range(1, n_t), 3, replace=False))
        a, b, c = cuts
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial Solution
    best_tour = nearest_neighbor()
    best_len = get_tour_length(best_tour)
    best_tour, best_len = fast_two_opt(best_tour, best_len)
    
    curr_tour = list(best_tour)
    curr_len = best_len

    # ILS Loop
    temp = best_len * 0.01
    while time.time() - start_time < time_limit * 0.95:
        # Perturb
        new_tour = double_bridge_perturb(curr_tour)
        new_len = get_tour_length(new_tour)
        
        # Local Search
        new_tour, new_len = fast_two_opt(new_tour, new_len)
        
        # Acceptance Criterion (Simulated Annealing style)
        if new_len < best_len:
            best_len = new_len
            best_tour = list(new_tour)
            curr_len = new_len
            curr_tour = list(new_tour)
        elif new_len < curr_len or np.random.random() < np.exp((curr_len - new_len) / temp):
            curr_len = new_len
            curr_tour = list(new_tour)
        
        # Cooling
        temp *= 0.99

    return best_tour
