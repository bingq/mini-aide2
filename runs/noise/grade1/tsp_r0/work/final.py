import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    diff = points[:, np.newaxis, :] - points[np.newaxis, :, :]
    dist = np.sqrt(np.sum(diff**2, axis=-1))
    
    # Precompute nearest neighbors for pruning (K=40)
    K = min(n - 1, 40)
    nn_matrix = np.argsort(dist, axis=1)[:, 1:K+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor(start_node=0):
        unvisited = list(range(n))
        unvisited.remove(start_node)
        tour = [start_node]
        curr = start_node
        while unvisited:
            dists = dist[curr, unvisited]
            idx = np.argmin(dists)
            curr = unvisited.pop(idx)
            tour.append(curr)
        return tour

    def local_search(tour, current_len, dlb):
        inv = [0] * n
        for i, node in enumerate(tour):
            inv[node] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                a = tour[i]
                if dlb[a]:
                    continue
                
                node_improved = False
                p_idx = (i - 1) % n
                next_idx = (i + 1) % n
                prev_a, next_a = tour[p_idx], tour[next_idx]
                dist_pa_a = dist[prev_a, a]
                dist_a_na = dist[a, next_a]
                
                for c in nn_matrix[a]:
                    j1 = inv[c]
                    j2 = (j1 + 1) % n
                    d = tour[j2]
                    
                    if c == prev_a or c == a or d == a:
                        continue

                    # 2-opt check: swap (prev_a, a) and (c, d)
                    delta_2opt = (dist[prev_a, c] + dist[a, d]) - (dist_pa_a + dist[c, d])
                    if delta_2opt < -1e-9:
                        if i < j1:
                            tour[i:j1+1] = tour[i:j1+1][::-1]
                        else:
                            size = (j1 - i + n) % n + 1
                            for k in range(size // 2):
                                idx1, idx2 = (i + k) % n, (j1 - k + n) % n
                                tour[idx1], tour[idx2] = tour[idx2], tour[idx1]
                        
                        for k, node_val in enumerate(tour): inv[node_val] = k
                        current_len += delta_2opt
                        dlb[prev_a] = dlb[a] = dlb[c] = dlb[d] = False
                        node_improved = improved = True
                        break
                    
                    # 2.5-opt check: re-insert 'a' between 'c' and 'd'
                    delta_move = (dist[c, a] + dist[a, d] + dist[prev_a, next_a]) - \
                                 (dist[c, d] + dist_pa_a + dist_a_na)
                    if delta_move < -1e-9:
                        node = tour.pop(i)
                        new_pos = inv[c]
                        if new_pos > i:
                            tour.insert(new_pos, node)
                        else:
                            tour.insert(new_pos + 1, node)
                        
                        for k, node_val in enumerate(tour): inv[node_val] = k
                        current_len += delta_move
                        dlb[prev_a] = dlb[a] = dlb[next_a] = dlb[c] = dlb[d] = False
                        node_improved = improved = True
                        break
                
                if not node_improved:
                    dlb[a] = True
                if time.time() - start_time > time_limit * 0.95:
                    return tour, current_len
        return tour, current_len

    def double_bridge_kick(tour):
        p = sorted(random.sample(range(1, n), 3))
        return tour[:p[0]] + tour[p[2]:] + tour[p[1]:p[2]] + tour[p[0]:p[1]]

    # Initial solution: Try multiple starting points for NN
    best_tour = None
    best_len = float('inf')
    num_seeds = min(n, 5)
    for s in range(0, n, n // num_seeds):
        t = nearest_neighbor(s)
        l = get_tour_length(t)
        if l < best_len:
            best_len = l
            best_tour = t
            
    dlb = [False] * n
    best_tour, best_len = local_search(best_tour, best_len, dlb)
    
    curr_tour, curr_len = list(best_tour), best_len

    while time.time() - start_time < time_limit * 0.93:
        kicked_tour = double_bridge_kick(curr_tour)
        kicked_len = get_tour_length(kicked_tour)
        dlb = [False] * n
        new_tour, new_len = local_search(kicked_tour, kicked_len, dlb)
        
        if new_len < curr_len:
            curr_tour, curr_len = new_tour, new_len
            if new_len < best_len:
                best_tour, best_len = list(new_tour), new_len
        elif random.random() < 0.01: # Slightly more aggressive hill-climbing
            curr_tour, curr_len = new_tour, new_len
            
    return best_tour
