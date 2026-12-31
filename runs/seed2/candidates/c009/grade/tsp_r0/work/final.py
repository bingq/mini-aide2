import numpy as np
import time
import math

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))
    
    # Precompute nearest neighbors for pruning
    nn_size = min(n - 1, 20)
    neighbors = np.argsort(dist, axis=1)[:, 1:nn_size+1]

    def get_length(tour):
        length = 0.0
        for i in range(n):
            length += dist[tour[i], tour[(i + 1) % n]]
        return length

    def farthest_insertion():
        tour = [0]
        unvisited = list(range(1, n))
        # First node
        dists_to_tour = dist[0]
        u = np.argmax(dists_to_tour)
        tour.append(u)
        unvisited.remove(u)
        
        while unvisited:
            dists_to_tour = np.min(dist[np.ix_(tour, unvisited)], axis=0)
            u_idx = np.argmax(dists_to_tour)
            u = unvisited[u_idx]
            
            best_inc = float('inf')
            best_pos = -1
            for i in range(len(tour)):
                v, w = tour[i], tour[(i + 1) % len(tour)]
                inc = dist[v, u] + dist[u, w] - dist[v, w]
                if inc < best_inc:
                    best_inc = inc
                    best_pos = i + 1
            tour.insert(best_pos, u)
            unvisited.remove(u)
        return tour

    def local_search(tour, length, tour_indices):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            if time.time() - start_time > time_limit * 0.9:
                break
            
            for i in range(n):
                u = tour[i]
                if dlb[u]: continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                found_move = False
                
                # 2-opt
                for v in neighbors[u]:
                    v_idx = tour_indices[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    if v == u or v == u_next or v_next == u: continue
                    
                    delta = dist[u, v] + dist[u_next, v_next] - dist[u, u_next] - dist[v, v_next]
                    if delta < -1e-7:
                        if i < v_idx:
                            tour[i+1:v_idx+1] = tour[i+1:v_idx+1][::-1]
                        else:
                            part = tour[i+1:] + tour[:v_idx+1]
                            part = part[::-1]
                            tour[i+1:] = part[:n-(i+1)]
                            tour[:v_idx+1] = part[n-(i+1):]
                        
                        length += delta
                        for idx in range(n): tour_indices[tour[idx]] = idx
                        dlb[u] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_move = improved = True
                        break
                
                if found_move: continue

                # Or-opt (1-node relocation)
                u_prev = tour[(i - 1) % n]
                gain_remove = dist[u_prev, u] + dist[u, u_next] - dist[u_prev, u_next]
                for v in neighbors[u]:
                    if v == u or v == u_prev or v == u_next: continue
                    v_idx = tour_indices[v]
                    v_next = tour[(v_idx + 1) % n]
                    
                    gain_insert = dist[v, u] + dist[u, v_next] - dist[v, v_next]
                    if gain_insert - gain_remove < -1e-7:
                        node = tour.pop(i)
                        # Re-find v_idx after pop
                        v_idx = tour.index(v)
                        tour.insert((v_idx + 1) % (n), node)
                        length += (gain_insert - gain_remove)
                        for idx in range(n): tour_indices[tour[idx]] = idx
                        dlb[u] = dlb[u_prev] = dlb[u_next] = dlb[v] = dlb[v_next] = False
                        found_move = improved = True
                        break
                
                if not found_move:
                    dlb[u] = True
        return tour, length

    # Initial Solution
    current_tour = farthest_insertion()
    current_len = get_length(current_tour)
    tour_indices = [0] * n
    for idx in range(n): tour_indices[current_tour[idx]] = idx
    
    current_tour, current_len = local_search(current_tour, current_len, tour_indices)
    best_tour, best_len = list(current_tour), current_len

    # Iterated Local Search
    T_start = 0.005 * current_len / n
    T = T_start
    
    while time.time() - start_time < time_limit * 0.95:
        # Perturbation: Double-Bridge move
        if n > 8:
            cuts = sorted(np.random.choice(range(n), 4, replace=False))
            a, b, c, d = cuts
            # Reorder segments: (0..a), (c..d), (b..c), (a..b), (d..n)
            temp_tour = current_tour[:a] + current_tour[c:d] + current_tour[b:c] + current_tour[a:b] + current_tour[d:]
            temp_len = get_length(temp_tour)
            for idx in range(n): tour_indices[temp_tour[idx]] = idx
            
            temp_tour, temp_len = local_search(temp_tour, temp_len, tour_indices)
            
            if temp_len < current_len or np.random.random() < math.exp((current_len - temp_len) / T):
                current_tour, current_len = temp_tour, temp_len
                if current_len < best_len:
                    best_tour, best_len = list(current_tour), current_len
            
            # Linear Cooling
            elapsed = (time.time() - start_time) / time_limit
            T = T_start * (1.0 - elapsed)
        else:
            break

    return best_tour
