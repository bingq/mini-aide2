import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    
    # Precompute distance matrix
    dists = np.linalg.norm(points[:, np.newaxis] - points, axis=2)
    
    # Precompute candidate lists (k nearest neighbors for each node)
    k_neighbors = min(n - 1, 32)
    candidates = np.argsort(dists, axis=1)[:, 1:k_neighbors+1]

    def get_tour_len(tour):
        length = 0.0
        for i in range(n):
            length += dists[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor_tour(start_node):
        tour = list(range(n))
        visited = [False] * n
        curr = start_node
        tour[0] = curr
        visited[curr] = True
        for i in range(1, n):
            best_d = 1e18
            next_node = -1
            row = dists[curr]
            for j in range(n):
                if not visited[j] and row[j] < best_d:
                    best_d = row[j]
                    next_node = j
            tour[i] = next_node
            visited[next_node] = True
            curr = next_node
        return tour

    def local_search_3_opt_lite(tour, current_len, deadline, dl_bits):
        best_tour = tour
        best_len = current_len
        pos = [0] * n
        for i, node in enumerate(best_tour):
            pos[node] = i
            
        improved = True
        while improved:
            improved = False
            for i in range(n):
                u = best_tour[i]
                if dl_bits[u]:
                    continue
                
                if time.time() > deadline:
                    return best_tour, best_len
                
                v_idx = (i + 1) % n
                v = best_tour[v_idx]
                dist_uv = dists[u, v]
                found_for_u = False
                
                for w in candidates[u]:
                    idx_w = pos[w]
                    idx_z = (idx_w + 1) % n
                    z = best_tour[idx_z]
                    
                    if z == u or w == v:
                        continue
                    
                    # 1. Try 2-opt swap
                    delta_2opt = (dists[u, w] + dists[v, z]) - (dist_uv + dists[w, z])
                    if delta_2opt < -1e-9:
                        a, b = v_idx, idx_w
                        if a <= b:
                            best_tour[a:b+1] = best_tour[a:b+1][::-1]
                            for k in range(a, b + 1): pos[best_tour[k]] = k
                        else:
                            part = (best_tour[a:] + best_tour[:b+1])[::-1]
                            split = n - a
                            best_tour[a:], best_tour[:b+1] = part[:split], part[split:]
                            for k in range(n): pos[best_tour[k]] = k
                        
                        dl_bits[u] = dl_bits[v] = dl_bits[w] = dl_bits[z] = False
                        best_len += delta_2opt
                        improved = found_for_u = True
                        break

                    # 2. Try Or-opt 1 (Relocate v)
                    next_v_idx = (v_idx + 1) % n
                    next_v = best_tour[next_v_idx]
                    if w != next_v:
                        delta_reloc1 = (dists[u, next_v] + dists[w, v] + dists[v, z]) - \
                                       (dist_uv + dists[v, next_v] + dists[w, z])
                        if delta_reloc1 < -1e-9:
                            node_v = best_tour.pop(v_idx)
                            new_idx_w = pos[w]
                            insert_pos = (new_idx_w + 1) if v_idx > new_idx_w else new_idx_w
                            best_tour.insert(insert_pos % n, node_v)
                            for k in range(n): pos[best_tour[k]] = k
                            dl_bits[u] = dl_bits[v] = dl_bits[w] = dl_bits[z] = dl_bits[next_v] = False
                            best_len += delta_reloc1
                            improved = found_for_u = True
                            break

                    # 3. Try Or-opt 2 (Relocate v and next_v)
                    if n > 5:
                        after_next_v_idx = (next_v_idx + 1) % n
                        after_next_v = best_tour[after_next_v_idx]
                        if w != next_v and w != after_next_v:
                            delta_reloc2 = (dists[u, after_next_v] + dists[w, v] + dists[next_v, z]) - \
                                           (dist_uv + dists[next_v, after_next_v] + dists[w, z])
                            if delta_reloc2 < -1e-9:
                                if v_idx < next_v_idx:
                                    n1, n2 = best_tour.pop(next_v_idx), best_tour.pop(v_idx)
                                else: # Wrap around case
                                    n1 = best_tour.pop(next_v_idx)
                                    n2 = best_tour.pop(v_idx if v_idx < n-1 else n-2)
                                
                                new_idx_w = pos[w]
                                # Simplified re-insertion for n=300
                                temp_tour = []
                                for node in best_tour:
                                    temp_tour.append(node)
                                    if node == w:
                                        temp_tour.append(n2)
                                        temp_tour.append(n1)
                                best_tour[:] = temp_tour
                                for k in range(n): pos[best_tour[k]] = k
                                dl_bits[u] = dl_bits[v] = dl_bits[next_v] = dl_bits[w] = dl_bits[z] = dl_bits[after_next_v] = False
                                best_len += delta_reloc2
                                improved = found_for_u = True
                                break
                
                if not found_for_u:
                    dl_bits[u] = True
        return best_tour, best_len

    def double_bridge_kick(tour):
        p = sorted(random.sample(range(1, n), 3))
        a, b, c = p
        new_tour = tour[:a] + tour[c:] + tour[b:c] + tour[a:b]
        affected = [tour[a-1], tour[a], tour[b-1], tour[b], tour[c-1], tour[c], tour[n-1], tour[0]]
        return new_tour, affected

    # Initial Construction
    best_tour = nearest_neighbor_tour(random.randint(0, n-1))
    best_len = get_tour_len(best_tour)
    
    deadline = start_time + time_limit * 0.96
    dl_bits = [False] * n
    best_tour, best_len = local_search_3_opt_lite(best_tour, best_len, deadline, dl_bits)
    
    # Iterated Local Search
    while time.time() < deadline:
        kicked_tour, affected = double_bridge_kick(best_tour)
        kicked_len = get_tour_len(kicked_tour)
        
        for node in affected:
            dl_bits[node] = False
            
        candidate_tour, candidate_len = local_search_3_opt_lite(kicked_tour, kicked_len, deadline, dl_bits)
        
        if candidate_len < best_len - 1e-9:
            best_len = candidate_len
            best_tour = candidate_tour
            
    return best_tour
