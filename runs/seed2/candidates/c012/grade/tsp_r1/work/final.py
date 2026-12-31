import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    """
    Solves the Euclidean TSP using an Iterated Local Search (ILS) framework.
    Features:
    - 2.5-opt Local Search (2-opt + Node Relocation)
    - Candidate Lists (25 nearest neighbors)
    - Don't-Look Bits (DLB) for efficiency
    - Time-dependent Simulated Annealing acceptance criterion
    """
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))
    if n == 3:
        return [0, 1, 2]

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff**2, axis=-1))

    # Precompute candidate lists (25 nearest neighbors)
    k_neighbors = min(n - 1, 25)
    candidates = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def get_nn_tour():
        visited = [False] * n
        tour = [0]
        visited[0] = True
        for _ in range(n - 1):
            curr = tour[-1]
            best_next = -1
            best_d = 1e18
            # Try candidates first
            for neighbor in candidates[curr]:
                if not visited[neighbor]:
                    best_next = neighbor
                    break
            if best_next == -1:
                for j in range(n):
                    if not visited[j]:
                        if dist_matrix[curr, j] < best_d:
                            best_d = dist_matrix[curr, j]
                            best_next = j
            tour.append(best_next)
            visited[best_next] = True
        return tour

    def local_search(tour, current_len, end_time_limit):
        best_len = current_len
        dlb = [False] * n
        pos = [0] * n
        for idx, node in enumerate(tour):
            pos[node] = idx

        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() > end_time_limit:
                    return tour, best_len
                
                u = tour[i]
                if dlb[u]:
                    continue
                
                node_improved = False
                v_idx = (i + 1) % n
                v = tour[v_idx]
                prev_u_idx = (i - 1) % n
                prev_u = tour[prev_u_idx]
                
                # 1. Node Relocation (Or-opt 1)
                base_delta = dist_matrix[prev_u, v] - (dist_matrix[prev_u, u] + dist_matrix[u, v])
                for w in candidates[u]:
                    if w == u or w == prev_u or w == v:
                        continue
                    w_idx = pos[w]
                    next_w_idx = (w_idx + 1) % n
                    next_w = tour[next_w_idx]
                    
                    delta = base_delta + (dist_matrix[w, u] + dist_matrix[u, next_w] - dist_matrix[w, next_w])
                    if delta < -1e-9:
                        if i < w_idx:
                            tour[i:w_idx] = tour[i+1:w_idx+1]
                            tour[w_idx] = u
                        else:
                            tour[w_idx+2:i+1] = tour[w_idx+1:i]
                            tour[w_idx+1] = u
                        
                        for idx in range(min(i, w_idx), max(i, w_idx) + 1):
                            pos[tour[idx]] = idx
                        best_len += delta
                        dlb[u] = dlb[v] = dlb[w] = dlb[prev_u] = dlb[next_w] = False
                        node_improved = improved = True
                        break

                if node_improved: continue

                # 2. 2-opt
                dist_uv = dist_matrix[u, v]
                for w in candidates[u]:
                    w_idx = pos[w]
                    x_idx = (w_idx + 1) % n
                    x = tour[x_idx]
                    if w == v or x == u or w == prev_u:
                        continue

                    delta = (dist_matrix[u, w] + dist_matrix[v, x]) - (dist_uv + dist_matrix[w, x])
                    if delta < -1e-9:
                        idx1, idx2 = i, w_idx
                        if idx1 > idx2: idx1, idx2 = idx2, idx1
                        tour[idx1+1:idx2+1] = tour[idx1+1:idx2+1][::-1]
                        for idx in range(idx1 + 1, idx2 + 1):
                            pos[tour[idx]] = idx
                        best_len += delta
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        node_improved = improved = True
                        break

                if not node_improved:
                    dlb[u] = True
        return tour, best_len

    def double_bridge(tour):
        size = len(tour)
        p = sorted(np.random.choice(range(1, size // 4 * 3), 3, replace=False))
        i, j, k = p[0], p[1], p[2]
        return tour[:i] + tour[k:] + tour[j:k] + tour[i:j]

    # Initial Solution
    curr_tour = get_nn_tour()
    curr_len = get_tour_length(curr_tour)
    curr_tour, curr_len = local_search(curr_tour, curr_len, start_time + time_limit * 0.4)
    
    best_tour = list(curr_tour)
    best_len = curr_len

    # ILS Loop with Simulated Annealing Acceptance
    # Initial temperature based on a fraction of the average edge length
    temp = best_len / n * 0.1
    
    while time.time() - start_time < time_limit - 0.05:
        # Perturb
        perturbed_tour = double_bridge(curr_tour)
        p_len = get_tour_length(perturbed_tour)
        
        # Local Search
        new_tour, new_len = local_search(perturbed_tour, p_len, start_time + time_limit - 0.02)
        
        # Acceptance Criterion
        if new_len < curr_len:
            curr_tour = new_tour
            curr_len = new_len
            if new_len < best_len:
                best_len = new_len
                best_tour = list(new_tour)
        else:
            # SA-style acceptance
            time_left = (time_limit - (time.time() - start_time)) / time_limit
            current_temp = temp * max(0, time_left)
            if current_temp > 0:
                prob = np.exp((curr_len - new_len) / current_temp)
                if np.random.rand() < prob:
                    curr_tour = new_tour
                    curr_len = new_len
            else:
                # Fallback to best if cooling finished
                curr_tour = list(best_tour)
                curr_len = best_len

    return best_tour
