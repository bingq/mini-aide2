import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    
    # Precompute neighbor lists (top 40 nearest neighbors for each node)
    nn_size = min(n - 1, 40)
    neighbors = np.argsort(dist, axis=1)[:, 1:nn_size+1]

    def get_nn_tour(start_node):
        tour = np.zeros(n, dtype=int)
        tour[0] = start_node
        unvisited = np.ones(n, dtype=bool)
        unvisited[start_node] = False
        curr = start_node
        for i in range(1, n):
            dists_from_curr = dist[curr]
            # Mask visited nodes with infinity
            dists_from_curr_masked = np.where(unvisited, dists_from_curr, np.inf)
            nxt = np.argmin(dists_from_curr_masked)
            tour[i] = nxt
            unvisited[nxt] = False
            curr = nxt
        return tour

    def get_tour_length(tour):
        return dist[tour[:-1], tour[1:]].sum() + dist[tour[-1], tour[0]]

    def fast_two_opt(tour, length, deadline, dlb):
        tour_pos = np.zeros(n, dtype=int)
        for i, node in enumerate(tour):
            tour_pos[node] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() > deadline:
                    return tour, length
                
                u = tour[i]
                if not dlb[u]:
                    node_improved = False
                    v_idx = (i + 1) % n
                    v = tour[v_idx]
                    
                    for w in neighbors[u]:
                        j = tour_pos[w]
                        z_idx = (j + 1) % n
                        z = tour[z_idx]
                        
                        if v == w or u == z:
                            continue
                        
                        # Current edges: (u,v) and (w,z)
                        # New edges: (u,w) and (v,z)
                        delta = (dist[u, w] + dist[v, z]) - (dist[u, v] + dist[w, z])
                        
                        if delta < -1e-9:
                            # Reverse segment between v and w
                            if i < j:
                                tour[i+1 : j+1] = tour[i+1 : j+1][::-1]
                                for k in range(i + 1, j + 1):
                                    tour_pos[tour[k]] = k
                            else:
                                # Wrap around case
                                part1 = tour[i+1:]
                                part2 = tour[:j+1]
                                rev = np.concatenate([part1, part2])[::-1]
                                split = len(part1)
                                tour[i+1:] = rev[:split]
                                tour[:j+1] = rev[split:]
                                for k in range(i + 1, n):
                                    tour_pos[tour[k]] = k
                                for k in range(0, j + 1):
                                    tour_pos[tour[k]] = k
                            
                            length += delta
                            v = w # Update v for the next neighbor check
                            dlb[u] = dlb[v] = dlb[w] = dlb[z] = False
                            node_improved = True
                            improved = True
                    
                    if not node_improved:
                        dlb[u] = True
            if not improved:
                break
        return tour, length

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        return np.concatenate([tour[:p[0]], tour[p[2]:], tour[p[1]:p[2]], tour[p[0]:p[1]]])

    deadline = start_time + time_limit * 0.95
    best_tour = get_nn_tour(0)
    best_len = get_tour_length(best_tour)
    dlb = np.zeros(n, dtype=bool)
    best_tour, best_len = fast_two_opt(best_tour, best_len, deadline, dlb)

    # Iterated Local Search
    while time.time() < deadline:
        curr_tour = double_bridge_kick(best_tour)
        curr_len = get_tour_length(curr_tour)
        dlb.fill(False)
        curr_tour, curr_len = fast_two_opt(curr_tour, curr_len, deadline, dlb)
        
        if curr_len < best_len:
            best_len = curr_len
            best_tour = curr_tour.copy()

    return [int(x) for x in best_tour]
