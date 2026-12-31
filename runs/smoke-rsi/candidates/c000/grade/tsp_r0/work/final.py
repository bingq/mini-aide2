import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_sq = np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1)
    dists = np.sqrt(dist_sq)

    # Candidate list: 60 nearest neighbors for each node
    k_neighbors = min(n - 1, 60)
    candidates = np.argsort(dist_sq, axis=1)[:, 1:k_neighbors+1]

    def get_length(tour):
        length = 0.0
        for i in range(n):
            length += dists[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor(seed=None):
        rng = np.random.RandomState(seed)
        tour = [rng.randint(n)]
        visited = [False] * n
        visited[tour[0]] = True
        for _ in range(n - 1):
            curr = tour[-1]
            nxt = -1
            # Try to pick from candidates first
            for cand in candidates[curr]:
                if not visited[cand]:
                    nxt = cand
                    break
            if nxt == -1:
                best_d = float('inf')
                for i in range(n):
                    if not visited[i]:
                        if dists[curr, i] < best_d:
                            best_d = dists[curr, i]
                            nxt = i
            tour.append(nxt)
            visited[nxt] = True
        return tour

    def fast_two_opt(tour, end_time, dlb):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        improved = True
        while improved:
            improved = False
            if time.time() > end_time: break
            
            for i in range(n):
                u = tour[i]
                if dlb[u]: continue
                
                v_idx = (i + 1) % n
                v = tour[v_idx]
                dist_uv = dists[u, v]
                
                found_improvement = False
                for w in candidates[u]:
                    idx_w = pos[w]
                    idx_x = (idx_w + 1) % n
                    x = tour[idx_x]
                    
                    if x == u or w == v: continue
                    
                    if dists[u, w] + dists[v, x] < dist_uv + dists[w, x]:
                        # Reverse the shorter segment to minimize pos updates
                        if (idx_w - i) % n < n // 2:
                            if i < idx_w:
                                start, end = i + 1, idx_w
                                tour[start:end+1] = tour[start:end+1][::-1]
                                for k in range(start, end + 1):
                                    pos[tour[k]] = k
                            else:
                                part = (tour[i+1:] + tour[:idx_w+1])[::-1]
                                split = n - (i + 1)
                                tour[i+1:] = part[:split]
                                tour[:idx_w+1] = part[split:]
                                for k in range(i + 1, n): pos[tour[k]] = k
                                for k in range(idx_w + 1): pos[tour[k]] = k
                        else:
                            if idx_x <= i:
                                start, end = idx_x, i
                                tour[start:end+1] = tour[start:end+1][::-1]
                                for k in range(start, end + 1):
                                    pos[tour[k]] = k
                            else:
                                part = (tour[idx_x:] + tour[:i+1])[::-1]
                                split = n - idx_x
                                tour[idx_x:] = part[:split]
                                tour[:i+1] = part[split:]
                                for k in range(idx_x, n): pos[tour[k]] = k
                                for k in range(i + 1): pos[tour[k]] = k
                        
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        dist_uv = dists[u, tour[(i + 1) % n]]
                        improved = found_improvement = True
                        if time.time() > end_time: break
                
                if not found_improvement:
                    dlb[u] = True
        return tour

    def double_bridge(tour):
        c = sorted(np.random.choice(range(1, n), 3, replace=False))
        # Returns nodes affected by the kick to reset DLB
        new_tour = tour[:c[0]] + tour[c[2]:] + tour[c[1]:c[2]] + tour[c[0]:c[1]]
        affected = [tour[c[0]-1], tour[c[0]], tour[c[1]-1], tour[c[1]], tour[c[2]-1], tour[c[2]], tour[-1], tour[0]]
        return new_tour, affected

    # Initial solution: best of 3 randomized starts
    best_tour = nearest_neighbor(42)
    best_len = get_length(best_tour)
    for s in [123, 999]:
        t = nearest_neighbor(s)
        l = get_length(t)
        if l < best_len:
            best_len, best_tour = l, t
            
    dlb = [False] * n
    best_tour = fast_two_opt(best_tour, start_time + 0.25, dlb)
    best_len = get_length(best_tour)
    curr_tour, curr_len = list(best_tour), best_len

    # ILS with Late Acceptance Hill Climbing
    history_size = 20
    history = [best_len] * history_size
    h_idx = 0
    limit = start_time + time_limit - 0.04
    
    while time.time() < limit:
        kicked, affected = double_bridge(curr_tour)
        dlb = [True] * n
        for node in affected: dlb[node] = False
        
        refined = fast_two_opt(kicked, limit, dlb)
        refined_len = get_length(refined)
        
        if refined_len < curr_len or refined_len <= history[h_idx]:
            curr_tour, curr_len = list(refined), refined_len
            if refined_len < best_len:
                best_len, best_tour = refined_len, list(refined)
        elif np.random.random() < 0.05:
            curr_tour, curr_len = list(best_tour), best_len
        
        history[h_idx] = curr_len
        h_idx = (h_idx + 1) % history_size

    return best_tour
