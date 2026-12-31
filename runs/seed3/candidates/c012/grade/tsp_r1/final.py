import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=-1))
    
    def get_nn_tour(start_node):
        tour = np.zeros(n, dtype=int)
        tour[0] = start_node
        visited = np.zeros(n, dtype=bool)
        visited[start_node] = True
        curr = start_node
        for i in range(1, n):
            dists = dist_matrix[curr].copy()
            dists[visited] = np.inf
            curr = np.argmin(dists)
            tour[i] = curr
            visited[curr] = True
        return tour

    def get_length(tour):
        return dist_matrix[tour[:-1], tour[1:]].sum() + dist_matrix[tour[-1], tour[0]]

    def local_search(tour, current_len):
        dlb = np.zeros(n, dtype=bool)
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                if dlb[tour[i]]:
                    continue
                
                if time.time() - start_time > time_limit * 0.95:
                    return tour, current_len
                
                a_idx = i
                b_idx = (i + 1) % n
                a, b = tour[a_idx], tour[b_idx]
                
                # 1. Vectorized 2-opt check
                js = np.arange(n)
                mask = np.ones(n, dtype=bool)
                mask[[i, (i - 1) % n, (i + 1) % n]] = False
                valid_js = js[mask]
                cs = tour[valid_js]
                ds = tour[(valid_js + 1) % n]
                
                gains_2opt = (dist_matrix[a, cs] + dist_matrix[b, ds]) - (dist_matrix[a, b] + dist_matrix[cs, ds])
                best_2opt_idx = np.argmin(gains_2opt)
                
                if gains_2opt[best_2opt_idx] < -1e-7:
                    j = valid_js[best_2opt_idx]
                    if i < j:
                        tour[i+1 : j+1] = tour[i+1 : j+1][::-1]
                    else:
                        part = np.concatenate([tour[i+1:], tour[:j+1]])[::-1]
                        split = n - (i + 1)
                        tour[i+1:] = part[:split]
                        tour[:j+1] = part[split:]
                    current_len += gains_2opt[best_2opt_idx]
                    improved = True
                    dlb[a] = dlb[b] = dlb[cs[best_2opt_idx]] = dlb[ds[best_2opt_idx]] = False
                    continue

                # 2. Node Relocation (1-insertion)
                next_b_idx = (i + 2) % n
                next_b = tour[next_b_idx]
                mask_reloc = np.ones(n, dtype=bool)
                mask_reloc[[i, (i + 1) % n]] = False
                valid_ks = js[mask_reloc]
                cs_reloc = tour[valid_ks]
                ds_reloc = tour[(valid_ks + 1) % n]
                
                gains_reloc = (dist_matrix[a, next_b] + dist_matrix[cs_reloc, b] + dist_matrix[b, ds_reloc]) - \
                              (dist_matrix[a, b] + dist_matrix[b, next_b] + dist_matrix[cs_reloc, ds_reloc])
                best_reloc_idx = np.argmin(gains_reloc)
                
                if gains_reloc[best_reloc_idx] < -1e-7:
                    k = valid_ks[best_reloc_idx]
                    node_b = tour[b_idx]
                    temp_tour = np.concatenate([tour[:b_idx], tour[b_idx+1:]])
                    new_k_idx = np.where(temp_tour == tour[k])[0][0]
                    tour = np.concatenate([temp_tour[:new_k_idx+1], [node_b], temp_tour[new_k_idx+1:]])
                    current_len += gains_reloc[best_reloc_idx]
                    improved = True
                    dlb[a] = dlb[next_b] = dlb[cs_reloc[best_reloc_idx]] = dlb[ds_reloc[best_reloc_idx]] = False
                else:
                    dlb[a] = True
                    
        return tour, current_len

    def double_bridge(tour, strength=1):
        for _ in range(strength):
            idx = sorted(np.random.choice(range(1, n), 3, replace=False))
            i, j, k = idx[0], idx[1], idx[2]
            tour = np.concatenate([tour[:i], tour[k:], tour[j:k], tour[i:j]])
        return tour

    # Multi-start initialization
    best_tour = None
    best_len = float('inf')
    num_starts = 4 if n > 200 else 8
    starts = np.linspace(0, n-1, num_starts, dtype=int)
    for s in starts:
        t = get_nn_tour(s)
        l = get_length(t)
        t, l = local_search(t, l)
        if l < best_len:
            best_len = l
            best_tour = t

    # ILS Loop
    stagnation = 0
    while time.time() - start_time < time_limit * 0.92:
        strength = 1 + (stagnation // 20)
        new_tour = double_bridge(best_tour.copy(), strength=strength)
        new_len = get_length(new_tour)
        new_tour, new_len = local_search(new_tour, new_len)
        
        if new_len < best_len - 1e-7:
            best_len = new_len
            best_tour = new_tour
            stagnation = 0
        else:
            stagnation += 1
            
    return best_tour.tolist()
