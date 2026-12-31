import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_matrix = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))

    # Precompute candidate neighbors (top K nearest)
    K = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        return dist_matrix[tour[:-1], tour[1:]].sum() + dist_matrix[tour[-1], tour[0]]

    def local_search(tour_arr, dlb, limit):
        pos = np.empty(n, dtype=int)
        pos[tour_arr] = np.arange(n)
        
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > limit:
                    return tour_arr
                u = tour_arr[i]
                if dlb[u]:
                    continue
                
                u_idx = i
                v_idx = (i + 1) % n
                v = tour_arr[v_idx]
                dist_uv = dist_matrix[u, v]
                
                found_better = False
                for w in neighbors[u]:
                    w_idx = pos[w]
                    x_idx = (w_idx + 1) % n
                    x = tour_arr[x_idx]
                    if w == v or x == u:
                        continue
                    
                    # 2-opt: replace (u,v) and (w,x) with (u,w) and (v,x)
                    delta2 = (dist_matrix[u, w] + dist_matrix[v, x]) - (dist_uv + dist_matrix[w, x])
                    if delta2 < -1e-7:
                        if u_idx < w_idx:
                            tour_arr[u_idx+1:w_idx+1] = tour_arr[u_idx+1:w_idx+1][::-1]
                        else:
                            tour_arr = np.roll(tour_arr, -v_idx)
                            new_w_idx = (w_idx - v_idx) % n
                            tour_arr[0:new_w_idx+1] = tour_arr[0:new_w_idx+1][::-1]
                        pos[tour_arr] = np.arange(n)
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        found_better = improved = True
                        break

                    # Or-opt 1: Move node v after w
                    y_idx = (v_idx + 1) % n
                    y = tour_arr[y_idx]
                    if w != y:
                        delta_or1 = (dist_matrix[u, y] + dist_matrix[w, v] + dist_matrix[v, x]) - \
                                    (dist_uv + dist_matrix[v, y] + dist_matrix[w, x])
                        if delta_or1 < -1e-7:
                            node_v = tour_arr[v_idx]
                            tour_arr = np.delete(tour_arr, v_idx)
                            # Re-calculate w_idx because delete shifted indices
                            new_w_idx = pos[w]
                            if v_idx < new_w_idx: new_w_idx -= 1
                            tour_arr = np.insert(tour_arr, (new_w_idx + 1) % n, node_v)
                            pos[tour_arr] = np.arange(n)
                            dlb[u] = dlb[v] = dlb[w] = dlb[x] = dlb[y] = False
                            found_better = improved = True
                            break
                            
                    # Or-opt 2: Move block (v, y) after w
                    z_idx = (y_idx + 1) % n
                    z = tour_arr[z_idx]
                    if w != y and w != z:
                        delta_or2 = (dist_matrix[u, z] + dist_matrix[w, v] + dist_matrix[y, x]) - \
                                    (dist_uv + dist_matrix[y, z] + dist_matrix[w, x])
                        if delta_or2 < -1e-7:
                            block = [tour_arr[v_idx], tour_arr[y_idx]]
                            # Remove indices in reverse to keep v_idx valid
                            if v_idx < y_idx:
                                tour_arr = np.delete(tour_arr, [v_idx, y_idx])
                            else:
                                tour_arr = np.delete(tour_arr, [v_idx])
                                tour_arr = np.delete(tour_arr, [y_idx])
                            new_w_idx = np.where(tour_arr == w)[0][0]
                            tour_arr = np.insert(tour_arr, (new_w_idx + 1) % n, block)
                            pos[tour_arr] = np.arange(n)
                            dlb[u] = dlb[v] = dlb[w] = dlb[x] = dlb[y] = dlb[z] = False
                            found_better = improved = True
                            break
                
                if not found_better:
                    dlb[u] = True
            if not improved: break
        return tour_arr

    def double_bridge(tour):
        idx = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = idx[0], idx[1], idx[2]
        return np.concatenate([tour[:a], tour[c:], tour[b:c], tour[a:b]])

    # Initial Nearest Neighbor Tour
    curr = 0
    tour = [curr]
    visited = np.zeros(n, dtype=bool)
    visited[curr] = True
    for _ in range(n - 1):
        dists = dist_matrix[curr]
        mask = ~visited
        next_node = np.where(mask)[0][np.argmin(dists[mask])]
        tour.append(next_node)
        visited[next_node] = True
        curr = next_node
    
    best_tour = np.array(tour)
    dlb = np.zeros(n, dtype=bool)
    best_tour = local_search(best_tour, dlb, start_time + time_limit * 0.4)
    best_len = get_tour_length(best_tour)
    
    curr_tour = np.copy(best_tour)
    while time.time() - start_time < time_limit * 0.92:
        perturbed = double_bridge(curr_tour)
        dlb = np.zeros(n, dtype=bool)
        candidate = local_search(perturbed, dlb, start_time + time_limit * 0.96)
        cand_len = get_tour_length(candidate)
        if cand_len < best_len:
            best_len = cand_len
            best_tour = np.copy(candidate)
            curr_tour = candidate
        elif cand_len < best_len * 1.01:
            curr_tour = candidate

    return best_tour.tolist()
