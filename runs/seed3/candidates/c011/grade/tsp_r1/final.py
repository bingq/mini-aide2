import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    def get_tour_length(tour):
        return dist_matrix[tour, np.roll(tour, -1)].sum()

    def local_search_25opt(tour, limit_time):
        best_tour = np.copy(tour)
        n_nodes = len(best_tour)
        dlb = np.zeros(n_nodes, dtype=bool)
        
        while time.time() - start_time < limit_time:
            improved_any = False
            for i in range(n_nodes):
                if dlb[i]:
                    continue
                
                idx_i = best_tour[i]
                idx_ni = best_tour[(i + 1) % n_nodes]
                
                # 1. Vectorized 2-opt check
                j_indices = (np.arange(i + 2, i + n_nodes - 1)) % n_nodes
                idx_js = best_tour[j_indices]
                idx_njs = best_tour[(j_indices + 1) % n_nodes]
                
                d_curr = dist_matrix[idx_i, idx_ni] + dist_matrix[idx_js, idx_njs]
                d_new = dist_matrix[idx_i, idx_js] + dist_matrix[idx_ni, idx_njs]
                deltas = d_new - d_curr
                
                best_j_idx = np.argmin(deltas)
                if deltas[best_j_idx] < -1e-7:
                    j = j_indices[best_j_idx]
                    start_rev, end_rev = (i + 1) % n_nodes, j
                    if start_rev <= end_rev:
                        best_tour[start_rev : end_rev + 1] = best_tour[start_rev : end_rev + 1][::-1]
                    else:
                        seg = np.concatenate([best_tour[start_rev:], best_tour[:end_rev + 1]])[::-1]
                        split = n_nodes - start_rev
                        best_tour[start_rev:] = seg[:split]
                        best_tour[:end_rev + 1] = seg[split:]
                    dlb[i] = dlb[j] = dlb[(i + 1) % n_nodes] = dlb[(j + 1) % n_nodes] = False
                    improved_any = True
                    continue

                # 2. Vectorized Node Insertion (1-shift)
                # Try moving node (i+1) to every other possible position
                idx_prev_i = best_tour[i]
                idx_target = best_tour[(i + 1) % n_nodes]
                idx_next_i = best_tour[(i + 2) % n_nodes]
                
                # Cost reduction by removing target node
                cost_rem = dist_matrix[idx_prev_i, idx_target] + dist_matrix[idx_target, idx_next_i] - dist_matrix[idx_prev_i, idx_next_i]
                
                # Insertion points: between j and j+1 (exclude edges adjacent to target)
                ins_j_indices = (np.arange(i + 2, i + n_nodes - 1)) % n_nodes
                idx_js_ins = best_tour[ins_j_indices]
                idx_njs_ins = best_tour[(ins_j_indices + 1) % n_nodes]
                
                # Cost increase by inserting target node
                cost_ins = dist_matrix[idx_js_ins, idx_target] + dist_matrix[idx_target, idx_njs_ins] - dist_matrix[idx_js_ins, idx_njs_ins]
                ins_deltas = cost_ins - cost_rem
                
                best_ins_idx = np.argmin(ins_deltas)
                if ins_deltas[best_ins_idx] < -1e-7:
                    j = ins_j_indices[best_ins_idx]
                    target_node = best_tour[(i + 1) % n_nodes]
                    temp_tour = np.delete(best_tour, (i + 1) % n_nodes)
                    new_j_pos = np.where(temp_tour == best_tour[j])[0][0]
                    best_tour = np.insert(temp_tour, (new_j_pos + 1) % len(temp_tour), target_node)
                    dlb[:] = False
                    improved_any = True
                else:
                    dlb[i] = True
            
            if not improved_any:
                break
        return best_tour

    def double_bridge_kick(tour):
        p = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = p
        return np.concatenate([tour[:a], tour[c:], tour[b:c], tour[a:b]])

    # Initial Tour: Nearest Neighbor
    current_tour = [0]
    unvisited = set(range(1, n))
    curr = 0
    while unvisited:
        unvisited_arr = np.array(list(unvisited))
        dists = dist_matrix[curr, unvisited_arr]
        next_node = unvisited_arr[np.argmin(dists)]
        current_tour.append(next_node)
        unvisited.remove(next_node)
        curr = next_node
    
    current_tour = np.array(current_tour)
    best_tour = local_search_25opt(current_tour, time_limit * 0.25)
    best_len = get_tour_length(best_tour)
    
    curr_tour, curr_len = np.copy(best_tour), best_len
    initial_temp, iteration = 0.02, 0

    while True:
        elapsed = time.time() - start_time
        if elapsed > time_limit * 0.95:
            break
            
        kicked = double_bridge_kick(curr_tour)
        refined = local_search_25opt(kicked, time_limit * 0.98)
        refined_len = get_tour_length(refined)
        
        # Metropolis Acceptance Criterion
        temp = initial_temp * (0.995 ** iteration)
        if refined_len < curr_len or (temp > 1e-7 and np.random.random() < np.exp((curr_len - refined_len) / temp)):
            curr_tour, curr_len = refined, refined_len
            if curr_len < best_len:
                best_tour, best_len = np.copy(curr_tour), curr_len
        
        iteration += 1

    return best_tour.tolist()
