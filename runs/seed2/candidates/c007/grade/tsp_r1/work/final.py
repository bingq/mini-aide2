import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))
    if n == 3:
        return [0, 1, 2]

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dists = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate lists (nearest neighbors)
    num_candidates = min(n - 1, 30)
    candidates = np.argsort(dists, axis=1)[:, 1:num_candidates + 1]

    def get_tour_length(tour):
        return dists[tour, np.roll(tour, -1)].sum()

    def nearest_neighbor():
        tour = [0]
        unvisited = set(range(1, n))
        curr = 0
        while unvisited:
            nxt = -1
            min_d = float('inf')
            for v in unvisited:
                d = dists[curr, v]
                if d < min_d:
                    min_d = d
                    nxt = v
            tour.append(nxt)
            unvisited.remove(nxt)
            curr = nxt
        return np.array(tour)

    def local_search(tour, tour_len):
        dlb = np.zeros(n, dtype=bool)
        pos = np.zeros(n, dtype=int)
        for i in range(n):
            pos[tour[i]] = i

        improved = True
        while improved:
            improved = False
            for i_idx in range(n):
                u = tour[i_idx]
                if dlb[u]:
                    continue
                
                v_idx = (i_idx + 1) % n
                v = tour[v_idx]
                dist_uv = dists[u, v]
                
                found_better = False
                # 1. Try 2-opt moves using candidates
                for w in candidates[u]:
                    if w == v or w == tour[(i_idx - 1) % n]:
                        continue
                    dist_uw = dists[u, w]
                    if dist_uw >= dist_uv:
                        continue
                    
                    w_idx = pos[w]
                    x_idx = (w_idx + 1) % n
                    x = tour[x_idx]
                    
                    d_old = dist_uv + dists[w, x]
                    d_new = dist_uw + dists[v, x]
                    
                    if d_new < d_old - 1e-9:
                        # Reverse segment between v and w
                        if i_idx < w_idx:
                            tour[i_idx+1 : w_idx+1] = tour[i_idx+1 : w_idx+1][::-1]
                        else:
                            # Wrap around: reverse the other segment to avoid complex slicing
                            # Reverse from x to u
                            if x_idx < i_idx:
                                tour[x_idx : i_idx+1] = tour[x_idx : i_idx+1][::-1]
                            else: # x_idx is at the end, u is at the beginning
                                tour[x_idx:] = tour[x_idx:][::-1] # This case shouldn't happen with logic
                        
                        for k in range(n): pos[tour[k]] = k
                        tour_len += (d_new - d_old)
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        found_better = True
                        break
                
                # 2. Try 1-node re-insertion if 2-opt didn't find a move
                if not found_better:
                    prev_u = tour[(i_idx - 1) % n]
                    dist_pu_u = dists[prev_u, u]
                    dist_u_v = dist_uv
                    dist_pu_v = dists[prev_u, v]
                    
                    for w in candidates[u]:
                        w_idx = pos[w]
                        x_idx = (w_idx + 1) % n
                        x = tour[x_idx]
                        if x == u or w == u: continue
                        
                        # Cost of removing u and inserting it between w and x
                        d_gain = (dist_pu_u + dist_u_v) - dist_pu_v
                        d_loss = (dists[w, u] + dists[u, x]) - dists[w, x]
                        
                        if d_gain > d_loss + 1e-9:
                            # Re-insert u
                            temp_u = tour[i_idx]
                            if i_idx < w_idx:
                                tour[i_idx:w_idx] = tour[i_idx+1:w_idx+1]
                                tour[w_idx] = temp_u
                            else:
                                tour[w_idx+2:i_idx+1] = tour[w_idx+1:i_idx]
                                tour[w_idx+1] = temp_u
                            
                            for k in range(n): pos[tour[k]] = k
                            tour_len -= (d_gain - d_loss)
                            dlb[prev_u] = dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                            found_better = True
                            break

                if found_better:
                    improved = True
                else:
                    dlb[u] = True
            
            if time.time() - start_time > time_limit * 0.85:
                break
        return tour, tour_len

    def double_bridge_perturb(tour):
        idx = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = idx
        return np.concatenate([tour[:a], tour[c:], tour[b:c], tour[a:b]])

    # Initial solution
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = local_search(current_tour, current_len)
    
    best_tour = current_tour.copy()
    best_len = current_len

    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.93:
        perturbed_tour = double_bridge_perturb(current_tour)
        new_tour, new_len = local_search(perturbed_tour, get_tour_length(perturbed_tour))
        
        if new_len < current_len:
            current_tour, current_len = new_tour, new_len
            if new_len < best_len:
                best_tour, best_len = new_tour.copy(), new_len
        elif np.random.random() < 0.015:
            current_tour, current_len = new_tour, new_len

    return best_tour.tolist()
