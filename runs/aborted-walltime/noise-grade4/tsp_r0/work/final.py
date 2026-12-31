import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))

    # Precompute nearest neighbors (candidate list)
    k_neighbors = min(n - 1, 40)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def fast_2opt(tour, current_len):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > time_limit * 0.95:
                    return tour, current_len
                
                u = tour[i]
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist_matrix[u, u_next]

                for v in neighbors[u]:
                    v_idx = pos[v]
                    # Standard 2-opt: check edges (i, i+1) and (v_idx, v_idx+1)
                    # We only need to process one direction (i < v_idx) to find the swap
                    # because the circular nature of the tour handles the other direction.
                    if i < v_idx:
                        j = v_idx
                        v_next_idx = (j + 1) % n
                        v_next = tour[v_next_idx]
                        
                        # Current edges: (u, u_next), (v, v_next)
                        # New edges: (u, v), (u_next, v_next)
                        delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                                (d_u_unext + dist_matrix[v, v_next])

                        if delta < -1e-7:
                            # Reverse segment [i+1, j]
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                            # Update positions for the reversed segment
                            for k in range(i + 1, j + 1):
                                pos[tour[k]] = k
                            current_len += delta
                            improved = True
                            # Update u_next for the next neighbor check
                            u_next = tour[u_next_idx]
                            d_u_unext = dist_matrix[u, u_next]
                    elif v_idx < i:
                        # Symmetric case: check (v_idx, v_idx+1) and (i, i+1)
                        # This is implicitly handled by the outer loop when i reaches v_idx
                        continue
        return tour, current_len

    # Initial Tour: Nearest Neighbor
    best_tour = [0]
    unvisited = set(range(1, n))
    curr = 0
    while unvisited:
        nxt = -1
        min_d = 1e18
        for cand in unvisited:
            d = dist_matrix[curr, cand]
            if d < min_d:
                min_d = d
                nxt = cand
        best_tour.append(nxt)
        unvisited.remove(nxt)
        curr = nxt
    
    best_len = get_tour_length(best_tour)
    best_tour, best_len = fast_2opt(best_tour, best_len)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        # Double-bridge kick (4-opt move)
        if n < 8: break
        idx = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = idx
        # Segments: [0..a], [a+1..b], [b+1..c], [c+1..n-1]
        # Perturb: A-D-C-B
        new_tour = best_tour[:a+1] + best_tour[c+1:d+1] + best_tour[b+1:c+1] + best_tour[a+1:b+1] + best_tour[d+1:]
        
        new_len = get_tour_length(new_tour)
        new_tour, new_len = fast_2opt(new_tour, new_len)
        
        if new_len < best_len:
            best_tour, best_len = new_tour, new_len

    return best_tour
