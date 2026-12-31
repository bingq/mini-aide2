import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))

    # 1. Initial Tour: Farthest Insertion
    tour = [0]
    unvisited = list(range(1, n))
    dists_to_tour = dist[0]
    
    # Second node: farthest from node 0
    next_node = np.argmax(dists_to_tour)
    tour.append(next_node)
    unvisited.remove(next_node)
    
    while unvisited:
        # Find unvisited node farthest from the current tour set
        d_sub = dist[np.ix_(tour, unvisited)]
        min_dists = np.min(d_sub, axis=0)
        idx = np.argmax(min_dists)
        node = unvisited.pop(idx)
        
        # Find best position to insert 'node'
        # Minimize: dist[u, node] + dist[node, v] - dist[u, v]
        t_arr = np.array(tour)
        t_next = np.roll(t_arr, -1)
        costs = dist[t_arr, node] + dist[node, t_next] - dist[t_arr, t_next]
        best_pos = np.argmin(costs) + 1
        tour.insert(best_pos, node)

    tour = np.array(tour)

    def get_length(t):
        return dist[t, np.roll(t, -1)].sum()

    def fast_2opt(t, limit):
        best_t = t.copy()
        n_nodes = len(t)
        improved = True
        while improved:
            improved = False
            if time.time() - start_time > limit:
                break
            for i in range(n_nodes - 2):
                # We want to swap edge (i, i+1) and (j, j+1)
                # New edges: (i, j) and (i+1, j+1)
                # Gain = d[i, j] + d[i+1, j+1] - (d[i, i+1] + d[j, j+1])
                A, B = best_t[i], best_t[i+1]
                
                # Indices for j: must be at least i+2 to avoid adjacent edges
                # Also j+1 must not wrap around to i
                js = np.arange(i + 2, n_nodes)
                C = best_t[js]
                D = best_t[(js + 1) % n_nodes]
                
                gains = dist[A, C] + dist[B, D] - dist[A, B] - dist[C, D]
                best_j_idx = np.argmin(gains)
                
                if gains[best_j_idx] < -1e-9:
                    j = js[best_j_idx]
                    best_t[i+1:j+1] = best_t[i+1:j+1][::-1]
                    improved = True
                    break # Restart scan
        return best_t

    # Initial refinement
    tour = fast_2opt(tour, start_time + time_limit * 0.4)
    best_tour = tour.copy()
    best_len = get_length(best_tour)

    # 2. Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        # Double-bridge kick
        if n < 8:
            new_t = best_tour.copy()
            np.random.shuffle(new_t)
        else:
            pos = sorted(np.random.choice(range(1, n), 3, replace=False))
            i, j, k = pos[0], pos[1], pos[2]
            # A-B-C-D -> A-D-C-B
            new_t = np.concatenate([best_tour[:i], best_tour[k:], best_tour[j:k], best_tour[i:j]])
        
        # Local search
        new_t = fast_2opt(new_t, start_time + time_limit * 0.95)
        new_len = get_length(new_t)
        
        if new_len < best_len:
            best_len = new_len
            best_tour = new_t.copy()
            tour = new_t
        else:
            # Acceptance: restart from best_tour to keep search focused
            tour = best_tour.copy()

    return best_tour.tolist()
