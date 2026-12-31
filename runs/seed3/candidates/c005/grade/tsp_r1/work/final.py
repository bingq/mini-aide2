import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix using float32 for speed
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_mat = np.sqrt(np.sum(diff**2, axis=-1)).astype(np.float32)
    
    def get_tour_length(tour_arr):
        return dist_mat[tour_arr, np.roll(tour_arr, -1)].sum()

    def fast_two_opt(tour_arr, current_len):
        best_len = current_len
        dlb = np.zeros(n, dtype=bool)
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > time_limit * 0.92:
                    return tour_arr, best_len
                
                u_idx = i
                v_idx = (i + 1) % n
                u = tour_arr[u_idx]
                v = tour_arr[v_idx]
                
                if dlb[u]:
                    continue
                
                # Vectorized search for j such that (j, j+1) is another edge
                # Disjoint edges: j cannot be i-1, i, or i+1
                indices = np.arange(n)
                mask = np.ones(n, dtype=bool)
                mask[[(i - 1) % n, i, (i + 1) % n]] = False
                js = indices[mask]
                ks = (js + 1) % n
                
                ws = tour_arr[js]
                zs = tour_arr[ks]
                
                # delta = (dist(u, w) + dist(v, z)) - (dist(u, v) + dist(w, z))
                deltas = (dist_mat[u, ws] + dist_mat[v, zs]) - (dist_mat[u, v] + dist_mat[ws, zs])
                
                best_idx = np.argmin(deltas)
                if deltas[best_idx] < -1e-5:
                    j = js[best_idx]
                    # Reverse segment between i+1 and j
                    start_seg = (i + 1) % n
                    end_seg = j
                    if start_seg <= end_seg:
                        tour_arr[start_seg:end_seg+1] = tour_arr[start_seg:end_seg+1][::-1]
                    else:
                        # Wrap-around reversal
                        part1 = tour_arr[start_seg:]
                        part2 = tour_arr[:end_seg+1]
                        rev = np.concatenate([part1, part2])[::-1]
                        tour_arr[start_seg:] = rev[:len(part1)]
                        tour_arr[:end_seg+1] = rev[len(part1):]
                    
                    best_len += deltas[best_idx]
                    improved = True
                    # Reset DLB for nodes involved in the new edges
                    dlb[u] = dlb[v] = dlb[tour_arr[j]] = dlb[tour_arr[(j+1)%n]] = False
                else:
                    dlb[u] = True
            
            if not improved:
                break
        return tour_arr, best_len

    def double_bridge_kick(tour_arr):
        # Split tour into 4 segments and reconnect as A-D-C-B
        if n < 8:
            idx = sorted(np.random.choice(range(1, n), 3, replace=False))
        else:
            idx = [0, 0, 0]
            idx[0] = np.random.randint(2, n - 6)
            idx[1] = np.random.randint(idx[0] + 2, n - 4)
            idx[2] = np.random.randint(idx[1] + 2, n - 2)
        return np.concatenate([tour_arr[:idx[0]], tour_arr[idx[2]:], tour_arr[idx[1]:idx[2]], tour_arr[idx[0]:idx[1]]])

    # 1. Initialization: Nearest Neighbor
    tour = [0]
    unvisited = list(range(1, n))
    curr = 0
    while unvisited:
        dists = dist_mat[curr, unvisited]
        idx = np.argmin(dists)
        curr = unvisited.pop(idx)
        tour.append(curr)
    
    tour_arr = np.array(tour)
    current_len = get_tour_length(tour_arr)
    
    # 2. Initial Local Search
    tour_arr, current_len = fast_two_opt(tour_arr, current_len)
    
    best_tour = tour_arr.copy()
    best_len = current_len
    
    # 3. Iterated Local Search
    while time.time() - start_time < time_limit * 0.88:
        # Perturbation
        kicked_tour = double_bridge_kick(best_tour)
        kicked_len = get_tour_length(kicked_tour)
        
        # Local Search
        refined_tour, refined_len = fast_two_opt(kicked_tour, kicked_len)
        
        # Acceptance: Hill Climbing
        if refined_len < best_len - 1e-5:
            best_tour = refined_tour
            best_len = refined_len
            
    return best_tour.tolist()
