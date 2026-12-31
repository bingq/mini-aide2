import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute neighbor lists (top k nearest neighbors)
    # For n=300, k=40 is a good balance between speed and quality
    k_neighbors = min(n - 1, 40)
    neighbors = np.argsort(dists, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dists[tour[i], tour[(i + 1) % n]]
        return length

    def fast_2opt(tour, current_len):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dlb = [False] * n  # Don't-look bits
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dists[u, u_next]
                
                found_improvement_for_u = False
                for v in neighbors[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v_next == u:
                        continue
                    
                    # 2-opt swap: (u, u_next) and (v, v_next) -> (u, v) and (u_next, v_next)
                    delta = dists[u, v] + dists[u_next, v_next] - d_u_unext - dists[v, v_next]
                    
                    if delta < -1e-7:
                        # Perform the reversal
                        a, b = u_next_idx, v_idx
                        if a < b:
                            tour[a:b+1] = tour[a:b+1][::-1]
                        else:
                            # Wrap around reversal
                            segment = (tour[a:] + tour[:b+1])[::-1]
                            split = n - a
                            tour[a:] = segment[:split]
                            tour[:b+1] = segment[split:]
                        
                        # Update positions for the reversed segment
                        for idx in range(n):
                            pos[tour[idx]] = idx
                        
                        current_len += delta
                        improved = True
                        found_improvement_for_u = True
                        # Reset don't-look bits for affected nodes
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        
                        # Update u_next for the next neighbor check
                        u_next = tour[u_next_idx]
                        d_u_unext = dists[u, u_next]
                
                if not found_improvement_for_u:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.95:
                break
        return tour, current_len

    def double_bridge_kick(tour):
        n_tour = len(tour)
        indices = sorted(random.sample(range(n_tour), 4))
        a, b, c, d = indices
        # Segments: [0,a], [a+1,b], [b+1,c], [c+1, n-1]
        p1 = tour[:a+1]
        p2 = tour[a+1:b+1]
        p3 = tour[b+1:c+1]
        p4 = tour[c+1:]
        return p1 + p4 + p3 + p2

    def nearest_neighbor_tour(start_node=0):
        visited = [False] * n
        tour = [start_node]
        visited[start_node] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_dist = float('inf')
            next_node = -1
            # Check neighbors first for speed
            for neighbor in neighbors[curr]:
                if not visited[neighbor]:
                    next_node = neighbor
                    break
            if next_node == -1:
                for i in range(n):
                    if not visited[i] and dists[curr, i] < best_dist:
                        best_dist = dists[curr, i]
                        next_node = i
            tour.append(next_node)
            visited[next_node] = True
        return tour

    # Initial solution
    best_tour = nearest_neighbor_tour(random.randint(0, n-1))
    best_len = get_tour_length(best_tour)
    best_tour, best_len = fast_2opt(best_tour, best_len)

    # ILS Loop
    while time.time() - start_time < time_limit * 0.9:
        # Shake
        kicked_tour = double_bridge_kick(best_tour)
        kicked_len = get_tour_length(kicked_tour)
        
        # Local Search
        new_tour, new_len = fast_2opt(kicked_tour, kicked_len)
        
        # Acceptance Criteria (Strict Descent for stability in short time)
        if new_len < best_len:
            best_tour = new_tour
            best_len = new_len
        elif random.random() < 0.01: # Small probability to accept slightly worse to escape plateaus
            if new_len < best_len * 1.005:
                best_tour = new_tour
                best_len = new_len

    return best_tour
