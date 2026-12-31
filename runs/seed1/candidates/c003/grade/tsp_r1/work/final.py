import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 4:
        return list(range(n))

    # Precompute distance matrix
    dist = np.linalg.norm(points[:, np.newaxis] - points[np.newaxis, :], axis=2)
    
    # Candidate lists (nearest neighbors)
    k_neighbors = min(n - 1, 25)
    candidates = [np.argsort(dist[i])[1:k_neighbors + 1].tolist() for i in range(n)]

    def get_tour_length(t):
        return sum(dist[t[i], t[(i + 1) % n]] for i in range(n))

    def local_search(tour, pos, dl_bits):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if time.time() - start_time > time_limit * 0.95:
                    return
                u = tour[i]
                if dl_bits[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_next = tour[u_next_idx]
                d_u_unext = dist[u, u_next]
                
                found_move = False
                # 2-opt moves
                for v in candidates[u]:
                    v_idx = pos[v]
                    v_next_idx = (v_idx + 1) % n
                    v_next = tour[v_next_idx]
                    
                    if v == u_next or v == tour[(i - 1) % n]:
                        continue
                    
                    if d_u_unext + dist[v, v_next] > dist[u, v] + dist[u_next, v_next] + 1e-9:
                        # Standard 2-opt swap
                        if i < v_idx:
                            a, b = i + 1, v_idx
                        else:
                            a, b = v_idx + 1, i
                        tour[a:b+1] = tour[a:b+1][::-1]
                        for k in range(a, b + 1):
                            pos[tour[k]] = k
                        dl_bits[u] = dl_bits[u_next] = dl_bits[v] = dl_bits[v_next] = False
                        found_move = improved = True
                        break
                
                if found_move: continue

                # Or-opt (1, 2, 3 node insertions)
                for length in [1, 2, 3]:
                    if n <= length + 3: continue
                    u_prev = tour[(i - 1) % n]
                    u_end_idx = (i + length - 1) % n
                    u_end = tour[u_end_idx]
                    u_after = tour[(u_end_idx + 1) % n]
                    
                    d_remove = dist[u_prev, u] + dist[u_end, u_after] - dist[u_prev, u_after]
                    
                    for v in candidates[u]:
                        v_idx = pos[v]
                        v_next_idx = (v_idx + 1) % n
                        if i <= v_idx < i + length or v_idx == i or v_idx == (i-1)%n:
                            continue
                        
                        v_next = tour[v_next_idx]
                        d_insert = dist[v, u] + dist[u_end, v_next] - dist[v, v_next]
                        
                        if d_remove > d_insert + 1e-9:
                            # Extract segment
                            if i + length <= n:
                                segment = tour[i:i+length]
                                del tour[i:i+length]
                            else:
                                segment = tour[i:] + tour[:(i+length)%n]
                                del tour[i:]
                                del tour[:(i+length)%n]
                            
                            # Re-insert segment
                            new_v_idx = 0
                            for k, node in enumerate(tour):
                                if node == v:
                                    new_v_idx = k
                                    break
                            ins_pos = (new_v_idx + 1) % (len(tour) + 1)
                            tour[ins_pos:ins_pos] = segment
                            
                            for k in range(n): pos[tour[k]] = k
                            dl_bits[u] = dl_bits[u_prev] = dl_bits[u_after] = dl_bits[v] = dl_bits[v_next] = False
                            found_move = improved = True
                            break
                    if found_move: break
                
                if not found_move:
                    dl_bits[u] = True

    def double_bridge(tour):
        p = sorted(random.sample(range(n), 4))
        return tour[:p[0]] + tour[p[2]:p[3]] + tour[p[1]:p[2]] + tour[p[0]:p[1]] + tour[p[3]:]

    # Initial Solution: Nearest Neighbor
    best_tour = []
    best_len = float('inf')
    
    while time.time() - start_time < time_limit * 0.9:
        curr_tour = [random.randint(0, n-1)]
        unvisited = set(range(n))
        unvisited.remove(curr_tour[0])
        while unvisited:
            curr = curr_tour[-1]
            nxt = min(unvisited, key=lambda x: dist[curr, x])
            curr_tour.append(nxt)
            unvisited.remove(nxt)
        
        pos = [0] * n
        for i, node in enumerate(curr_tour): pos[node] = i
        dl_bits = [False] * n
        local_search(curr_tour, pos, dl_bits)
        
        curr_len = get_tour_length(curr_tour)
        if curr_len < best_len:
            best_len, best_tour = curr_len, list(curr_tour)
        
        # ILS loop
        for _ in range(40):
            if time.time() - start_time > time_limit * 0.9: break
            kicked = double_bridge(list(curr_tour))
            k_pos = [0] * n
            for i, node in enumerate(kicked): k_pos[node] = i
            local_search(kicked, k_pos, [False] * n)
            k_len = get_tour_length(kicked)
            if k_len < curr_len:
                curr_len, curr_tour = k_len, kicked
                if k_len < best_len:
                    best_len, best_tour = k_len, list(kicked)
            elif random.random() < 0.03:
                curr_len, curr_tour = k_len, kicked

    return best_tour
