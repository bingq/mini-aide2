import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))
    
    # Precompute candidate lists (nearest neighbors)
    num_neighbors = min(n - 1, 20)
    neighbors = np.argsort(dist, axis=1)[:, 1:num_neighbors+1]

    def get_tour_length(tour):
        return dist[tour[:-1], tour[1:]].sum() + dist[tour[-1], tour[0]]

    def opt_2(tour, current_len, limit_time):
        best_len = current_len
        dlb = [False] * n  # Don't-look bits
        
        # To quickly find position of a node in the tour
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i

        improved = True
        while improved and time.time() - start_time < limit_time:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                idx_v = (i + 1) % n
                v = tour[idx_v]
                dist_uv = dist[u, v]
                
                # Check neighbors of u for potential 2-opt moves
                for w in neighbors[u]:
                    idx_w = pos[w]
                    idx_x = (idx_w + 1) % n
                    x = tour[idx_x]
                    
                    if x == u or w == v:
                        continue
                    
                    # Current edges: (u, v) and (w, x)
                    # New edges: (u, w) and (v, x)
                    delta = (dist[u, w] + dist[v, x]) - (dist_uv + dist[w, x])
                    
                    if delta < -1e-7:
                        # Perform 2-opt swap
                        if i < idx_w:
                            tour[i+1:idx_w+1] = tour[i+1:idx_w+1][::-1]
                        else:
                            # Wrap around case
                            part = (tour[i+1:] + tour[:idx_w+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:idx_w+1] = part[split:]
                        
                        # Update positions
                        for k in range(n):
                            pos[tour[k]] = k
                        
                        best_len += delta
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        node_improved = True
                        improved = True
                        # Update v and dist_uv for the new tour configuration
                        v = tour[(i + 1) % n]
                        dist_uv = dist[u, v]

                if not node_improved:
                    dlb[u] = True
        return best_len

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    # Initialization: Nearest Neighbor from node 0
    best_tour = [0]
    unvisited = set(range(1, n))
    curr = 0
    while unvisited:
        nxt = min(unvisited, key=lambda x: dist[curr, x])
        unvisited.remove(nxt)
        best_tour.append(nxt)
        curr = nxt
    
    best_len = get_tour_length(best_tour)
    best_len = opt_2(best_tour, best_len, time_limit * 0.5)

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.9:
        curr_tour = double_bridge_kick(best_tour)
        curr_len = get_tour_length(curr_tour)
        curr_len = opt_2(curr_tour, curr_len, time_limit * 0.95)
        
        if curr_len < best_len:
            best_len = curr_len
            best_tour = curr_tour

    return best_tour
