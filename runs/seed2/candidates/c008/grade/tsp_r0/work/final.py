import numpy as np
import time
import random
import math

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2, axis=-1))

    # Precompute candidate lists (20 nearest neighbors)
    candidates = []
    for i in range(n):
        indices = np.argsort(dist_matrix[i])
        candidates.append(indices[1:21].tolist())

    def get_tour_length(tour):
        length = 0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor():
        unvisited = set(range(1, n))
        tour = [0]
        current = 0
        while unvisited:
            nxt = min(unvisited, key=lambda x: dist_matrix[current, x])
            tour.append(nxt)
            unvisited.remove(nxt)
            current = nxt
        return tour

    def apply_2opt(tour, pos, i, j):
        # Reverse segment tour[i+1:j+1]
        l, r = i + 1, j
        while l < r:
            u, v = tour[l], tour[r]
            tour[l], tour[r] = v, u
            pos[u], pos[v] = r, l
            l += 1
            r -= 1

    def apply_reinsertion(tour, pos, i, j, length):
        # Re-insert segment of 'length' starting at i to after position j
        segment = []
        for _ in range(length):
            segment.append(tour.pop(i))
        
        if i < j:
            new_j = j - length + 1
        else:
            new_j = j + 1
            
        for node in reversed(segment):
            tour.insert(new_j, node)
        
        # Update pos array for the whole tour (simple for n=300)
        for k in range(n):
            pos[tour[k]] = k

    def local_search(tour, pos, dl_bits):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dl_bits[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                u_prev_idx = (i - 1) % n
                u_next = tour[u_next_idx]
                u_prev = tour[u_prev_idx]
                
                found_move = False
                # 2-opt moves
                for v in candidates[u]:
                    j = pos[v]
                    if j == i or j == u_next_idx or j == u_prev_idx:
                        continue
                    
                    idx1, idx2 = (i, j) if i < j else (j, i)
                    a, b = tour[idx1], tour[idx1+1]
                    c, d = tour[idx2], tour[(idx2+1)%n]
                    
                    if dist_matrix[a, b] + dist_matrix[c, d] > dist_matrix[a, c] + dist_matrix[b, d]:
                        apply_2opt(tour, pos, idx1, idx2)
                        dl_bits[a] = dl_bits[b] = dl_bits[c] = dl_bits[d] = False
                        found_move = improved = True
                        break
                
                if found_move: continue

                # Or-opt (1-node and 2-node re-insertion)
                for length in [1, 2]:
                    if n - length < 4: continue
                    for v in candidates[u]:
                        j = pos[v]
                        # Segment starts at i, length is 'length'
                        # We want to move tour[i:i+length] to after j
                        # Check if j is inside or adjacent to the segment
                        if i <= j < (i + length) or j == (i - 1) % n:
                            continue
                        
                        # Indices for re-insertion
                        seg_start = i
                        seg_end = (i + length - 1) % n
                        if seg_start + length > n: continue # Simplify: don't wrap segment
                        
                        s_prev = tour[(seg_start - 1) % n]
                        s_last = tour[seg_end]
                        s_next = tour[(seg_end + 1) % n]
                        v_next = tour[(j + 1) % n]
                        
                        old_d = dist_matrix[s_prev, tour[seg_start]] + dist_matrix[s_last, s_next] + dist_matrix[v, v_next]
                        new_d = dist_matrix[s_prev, s_next] + dist_matrix[v, tour[seg_start]] + dist_matrix[s_last, v_next]
                        
                        if old_d > new_d + 1e-9:
                            apply_reinsertion(tour, pos, seg_start, j, length)
                            dl_bits[s_prev] = dl_bits[s_next] = dl_bits[v] = dl_bits[v_next] = False
                            found_move = improved = True
                            break
                    if found_move: break
                
                if not found_move:
                    dl_bits[u] = True
            
            if time.time() - start_time > time_limit * 0.95:
                break
        return tour

    def double_bridge_kick(tour):
        n_t = len(tour)
        a, b, c = sorted(random.sample(range(1, n_t), 3))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial Solution
    current_tour = nearest_neighbor()
    pos = [0] * n
    for idx, node in enumerate(current_tour):
        pos[node] = idx
        
    dl_bits = [False] * n
    current_tour = local_search(current_tour, pos, dl_bits)
    best_tour = list(current_tour)
    best_length = get_tour_length(best_tour)
    current_length = best_length

    # ILS Loop with SA-style acceptance
    temp = best_length / n * 0.1
    cooling_rate = 0.995

    while time.time() - start_time < time_limit * 0.9:
        kicked_tour = double_bridge_kick(current_tour)
        k_pos = [0] * n
        for idx, node in enumerate(kicked_tour):
            k_pos[node] = idx
        
        dl_bits = [False] * n
        new_tour = local_search(kicked_tour, k_pos, dl_bits)
        new_length = get_tour_length(new_tour)
        
        if new_length < best_length:
            best_tour = list(new_tour)
            best_length = new_length
            current_tour = new_tour
            current_length = new_length
        else:
            delta = new_length - current_length
            if delta < 0 or (temp > 1e-6 and random.random() < math.exp(-delta / temp)):
                current_tour = new_tour
                current_length = new_length
        
        temp *= cooling_rate

    return best_tour
