import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    # Farthest Insertion Initialization
    def farthest_insertion():
        unvisited = list(range(1, n))
        tour = [0]
        
        # Find second node (farthest from 0)
        farthest_node = unvisited[np.argmax(dist_matrix[0, unvisited])]
        tour.append(farthest_node)
        unvisited.remove(farthest_node)
        
        while unvisited:
            # Find node in unvisited that is farthest from the current tour
            dists_to_tour = np.min(dist_matrix[np.ix_(unvisited, tour)], axis=1)
            f_idx = np.argmax(dists_to_tour)
            u = unvisited.pop(f_idx)
            
            # Find best insertion place
            best_inc = float('inf')
            best_pos = -1
            for i in range(len(tour)):
                j = (i + 1) % len(tour)
                inc = dist_matrix[tour[i], u] + dist_matrix[u, tour[j]] - dist_matrix[tour[i], tour[j]]
                if inc < best_inc:
                    best_inc = inc
                    best_pos = j
            tour.insert(best_pos, u)
        return tour

    # Candidate list: 20 nearest neighbors for each node
    candidate_size = min(20, n - 1)
    candidate_list = np.argsort(dist_matrix, axis=1)[:, 1:candidate_size + 1]

    def local_search(tour):
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
        
        dl_bits = [False] * n
        improved = True
        while improved:
            improved = False
            for u in range(n):
                if dl_bits[u]:
                    continue
                
                found_for_u = False
                u_idx = pos[u]
                u_prev = tour[(u_idx - 1) % n]
                u_next = tour[(u_idx + 1) % n]

                # 1. Try Node Insertion (Relocate u)
                for v in candidate_list[u]:
                    v_idx = pos[v]
                    v_next = tour[(v_idx + 1) % n]
                    if v == u_prev or v == u:
                        continue
                    
                    # Cost of removing u and inserting it after v
                    # Current: (u_prev-u) + (u-u_next) + (v-v_next)
                    # New: (u_prev-u_next) + (v-u) + (u-v_next)
                    delta = (dist_matrix[u_prev, u_next] + dist_matrix[v, u] + dist_matrix[u, v_next]) - \
                            (dist_matrix[u_prev, u] + dist_matrix[u, u_next] + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Perform insertion
                        if u_idx < v_idx:
                            tour[u_idx:v_idx] = tour[u_idx+1:v_idx+1]
                            tour[v_idx] = u
                        else:
                            tour[v_idx+1:u_idx+1] = tour[v_idx:u_idx]
                            tour[v_idx+1] = u
                        
                        for i, node in enumerate(tour): pos[node] = i
                        dl_bits[u] = dl_bits[u_prev] = dl_bits[u_next] = dl_bits[v] = dl_bits[v_next] = False
                        found_for_u = improved = True
                        break

                if found_for_u: continue

                # 2. Try 2-opt
                for v in candidate_list[u]:
                    v_idx = pos[v]
                    # Check edge (u, u_next) and (v, v_next)
                    v_next = tour[(v_idx + 1) % n]
                    if v == u_prev or v == u or v == u_next:
                        continue
                    
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (dist_matrix[u, u_next] + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        i, j = (u_idx + 1) % n, v_idx
                        if i <= j:
                            tour[i:j+1] = tour[i:j+1][::-1]
                        else:
                            new_segment = (tour[i:] + tour[:j+1])[::-1]
                            split = n - i
                            tour[i:] = new_segment[:split]
                            tour[:j+1] = new_segment[split:]
                        
                        for k, node in enumerate(tour): pos[node] = k
                        dl_bits[u] = dl_bits[u_next] = dl_bits[v] = dl_bits[v_next] = False
                        found_for_u = improved = True
                        break
                
                if not found_for_u:
                    dl_bits[u] = True
        return tour

    def double_bridge_kick(tour):
        size = n // 4
        a, b, c, d = sorted(np.random.choice(range(n), 4, replace=False))
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    current_tour = farthest_insertion()
    current_tour = local_search(current_tour)
    current_len = get_tour_length(current_tour)
    
    best_tour = list(current_tour)
    best_len = current_len

    # ILS Loop
    iteration = 0
    while time.time() - start_time < time_limit - 0.05:
        # Perturb
        new_tour = double_bridge_kick(current_tour)
        # Local Search
        new_tour = local_search(new_tour)
        new_len = get_tour_length(new_tour)
        
        # Acceptance (Hill Climbing with occasional random restarts if stuck could be better, but simple is robust)
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if new_len < best_len:
                best_tour = list(new_tour)
                best_len = new_len
        elif iteration % 50 == 0: # Simple restart mechanism
             current_tour = best_tour
        
        iteration += 1

    return best_tour
