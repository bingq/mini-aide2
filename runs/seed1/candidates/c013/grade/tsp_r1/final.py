import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))

    # Precompute candidate neighbors (top 25)
    K = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def get_initial_tour():
        # Randomized Nearest Neighbor
        best_t = None
        best_l = float('inf')
        # Try a few different starting points if time allows
        for start_node in np.random.choice(range(n), min(n, 5), replace=False):
            unvisited = [True] * n
            tour = [start_node]
            unvisited[start_node] = False
            curr = start_node
            for _ in range(n - 1):
                # Find nearest unvisited
                min_d = float('inf')
                nxt = -1
                # Check neighbors first for speed
                for neighbor in neighbors[curr]:
                    if unvisited[neighbor]:
                        min_d = dist_matrix[curr, neighbor]
                        nxt = neighbor
                        break
                if nxt == -1:
                    for j in range(n):
                        if unvisited[j] and dist_matrix[curr, j] < min_d:
                            min_d = dist_matrix[curr, j]
                            nxt = j
                tour.append(nxt)
                unvisited[nxt] = False
                curr = nxt
            l = get_tour_length(tour)
            if l < best_l:
                best_l = l
                best_t = tour
        return best_t

    def two_opt(tour, end_time):
        tour = list(tour)
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        improved = True
        while improved:
            improved = False
            if time.time() > end_time:
                break
            for i in range(n):
                u = tour[i]
                v_idx = (i + 1) % n
                v = tour[v_idx]
                dist_uv = dist_matrix[u, v]
                
                for w in neighbors[u]:
                    if w == u or w == v:
                        continue
                    
                    w_idx = pos[w]
                    x_idx = (w_idx + 1) % n
                    x = tour[x_idx]
                    
                    # Current edges: (u, v) and (w, x)
                    # New edges: (u, w) and (v, x)
                    if dist_matrix[u, w] + dist_matrix[v, x] < dist_uv + dist_matrix[w, x]:
                        # Standard 2-opt swap: reverse segment between v and w
                        if i < w_idx:
                            tour[i+1:w_idx+1] = reversed(tour[i+1:w_idx+1])
                        else:
                            # Wrap around case: reverse from v to end and start to w
                            # Easier to just rotate the tour so i is at the end
                            tour = tour[i+1:] + tour[:i+1]
                            # Now u is at index n-1, v is at index 0
                            # Re-calculate w_idx in the rotated tour
                            new_pos_w = (w_idx - (i + 1)) % n
                            tour[0:new_pos_w+1] = reversed(tour[0:new_pos_w+1])
                        
                        # Update positions
                        for k, node in enumerate(tour):
                            pos[node] = k
                        improved = True
                        break # Move to next i
        return tour

    def double_bridge(tour):
        if n < 8:
            return tour[::-1]
        indices = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = indices
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Main ILS Loop
    current_tour = get_initial_tour()
    current_tour = two_opt(current_tour, start_time + time_limit * 0.2)
    best_tour = list(current_tour)
    best_len = get_tour_length(best_tour)

    while time.time() - start_time < time_limit * 0.9:
        # Perturb
        candidate = double_bridge(current_tour)
        # Local Search
        candidate = two_opt(candidate, start_time + time_limit * 0.95)
        candidate_len = get_tour_length(candidate)
        
        if candidate_len < best_len:
            best_tour = list(candidate)
            best_len = candidate_len
            current_tour = list(candidate)
        else:
            # Acceptance criterion: small chance to accept worse to escape local optima
            if np.random.random() < 0.05:
                current_tour = list(candidate)
            else:
                current_tour = list(best_tour)

    return best_tour
