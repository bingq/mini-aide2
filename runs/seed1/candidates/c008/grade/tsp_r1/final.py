import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dists = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))
    
    # Precompute nearest neighbors for candidate moves
    # Using a small candidate list significantly speeds up 2-opt
    num_candidates = min(n - 1, 20)
    candidates = np.argsort(dists, axis=1)[:, 1:num_candidates+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dists[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            next_node = min(unvisited, key=lambda x: dists[current, x])
            unvisited.remove(next_node)
            tour.append(next_node)
            current = next_node
        return tour

    def two_opt(tour, dlb):
        improved_any = False
        for i in range(n):
            u = tour[i]
            if dlb[u]:
                continue
            
            improved_u = False
            u_next_idx = (i + 1) % n
            v_idx_after_u = (i + 1) % n
            u_next = tour[u_next_idx]
            dist_u_unext = dists[u, u_next]

            # Check candidates for u
            for v in candidates[u]:
                # Find where v is in the current tour
                # This is a bit slow in Python; let's use a position lookup
                v_idx = pos[v]
                v_next_idx = (v_idx + 1) % n
                v_next = tour[v_next_idx]
                
                if v == u_next or v == tour[(i - 1) % n]:
                    continue

                # 2-opt move: replace (u, u_next) and (v, v_next) with (u, v) and (u_next, v_next)
                # This is valid if we reverse the segment between u_next and v
                if dists[u, v] + dists[u_next, v_next] < dist_u_unext + dists[v, v_next]:
                    # Perform reversal
                    if i < v_idx:
                        tour[i+1:v_idx+1] = tour[i+1:v_idx+1][::-1]
                    else:
                        # Wrap around case
                        part = tour[i+1:] + tour[:v_idx+1]
                        part = part[::-1]
                        split = n - (i + 1)
                        tour[i+1:] = part[:split]
                        tour[:v_idx+1] = part[split:]
                    
                    # Update positions
                    for k in range(n): pos[tour[k]] = k
                    
                    dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                    improved_u = True
                    improved_any = True
                    # Refresh u_next after swap
                    u_next = tour[u_next_idx]
                    dist_u_unext = dists[u, u_next]
            
            if not improved_u:
                dlb[u] = True
        return improved_any

    def double_bridge_perturb(tour):
        # Split tour into 4 segments and recombine them
        a, b, c, d = sorted(np.random.choice(range(n), 4, replace=False))
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    current_tour = nearest_neighbor()
    pos = [0] * n
    for i in range(n): pos[current_tour[i]] = i
    
    dlb = [False] * n
    while two_opt(current_tour, dlb):
        pass
    
    best_tour = list(current_tour)
    best_length = get_tour_length(best_tour)

    # Iterated Local Search
    iteration = 0
    while time.time() - start_time < time_limit * 0.9:
        # Perturb
        new_tour = double_bridge_perturb(best_tour)
        for i in range(n): pos[new_tour[i]] = i
        
        # Local Search
        dlb = [False] * n
        while two_opt(new_tour, dlb):
            if time.time() - start_time > time_limit * 0.95:
                break
        
        new_length = get_tour_length(new_tour)
        if new_length < best_length:
            best_tour = new_tour
            best_length = new_length
        
        iteration += 1

    return best_tour
