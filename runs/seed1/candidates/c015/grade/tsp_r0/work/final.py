import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))

    # Precompute neighbor list (top K nearest neighbors for each node)
    K = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    # Initial solution: Nearest Neighbor
    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            next_node = min(unvisited, key=lambda x: dist_matrix[current, x])
            tour.append(next_node)
            unvisited.remove(next_node)
            current = next_node
        return tour

    def two_opt(tour, dlb):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        improved_total = False
        any_improvement = True
        while any_improvement:
            any_improvement = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                dist_u_unext = dist_matrix[u, u_next]
                
                improved_u = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u or v == u_next or v_next == u:
                        continue
                    
                    # Current edges: (u, u_next) and (v, v_next)
                    # New edges: (u, v) and (u_next, v_next)
                    delta = dist_matrix[u, v] + dist_matrix[u_next, v_next] - dist_u_unext - dist_matrix[v, v_next]
                    
                    if delta < -1e-9:
                        # Standard 2-opt swap: reverse segment between u_next and v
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
                        for idx in range(n):
                            pos[tour[idx]] = idx
                        
                        # Reset DLB for affected nodes
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = 0
                        improved_u = True
                        any_improvement = True
                        improved_total = True
                        # Re-fetch u_next after swap
                        u_next = tour[(i + 1) % n]
                        dist_u_unext = dist_matrix[u, u_next]
                
                if not improved_u:
                    dlb[u] = 1
            
            if time.time() - start_time > time_limit * 0.95:
                break
        return tour, improved_total

    def double_bridge_kick(tour):
        # Split tour into 4 segments and recombine
        n_tour = len(tour)
        idx = sorted(np.random.choice(range(n_tour), 4, replace=False))
        a, b, c, d = idx
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Main ILS Loop
    current_tour = nearest_neighbor()
    dlb = [0] * n
    current_tour, _ = two_opt(current_tour, dlb)
    best_tour = list(current_tour)
    best_length = get_tour_length(best_tour)

    while time.time() - start_time < time_limit * 0.9:
        # Perturbation
        kicked_tour = double_bridge_kick(current_tour)
        # Local Search
        dlb = [0] * n
        new_tour, _ = two_opt(kicked_tour, dlb)
        new_length = get_tour_length(new_tour)
        
        if new_length < best_length:
            best_tour = list(new_tour)
            best_length = new_length
            current_tour = list(new_tour)
        else:
            # Acceptance criterion: only accept better (Hill Climbing style ILS)
            # or occasionally accept slightly worse to explore? 
            # For 1s on n=300, staying with best is often safer.
            pass

    return best_tour
