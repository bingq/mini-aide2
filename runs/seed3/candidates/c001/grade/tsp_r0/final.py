import numpy as np
import time
import random

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))
    
    # Precompute neighbor lists (top K nearest neighbors)
    K = min(n - 1, 25)
    neighbors = []
    for i in range(n):
        # Sort indices by distance, excluding the node itself
        idx = np.argsort(dist_matrix[i])
        neighbors.append(idx[1:K+1].tolist())

    def get_tour_length(tour):
        length = 0.0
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

    def local_search(tour, best_len):
        dlb = [False] * n
        improved = True
        while improved:
            improved = False
            for i in range(n):
                if dlb[tour[i]]:
                    continue
                
                node_improved = False
                u_idx = i
                v_idx = (i + 1) % n
                u, v = tour[u_idx], tour[v_idx]
                
                # 2-opt moves using neighbor list
                for neighbor in neighbors[u]:
                    # Find neighbor in tour
                    # We look for edge (neighbor, neighbor_next) to swap with (u, v)
                    # This is a standard 2-opt: (u, v) and (w, x) -> (u, w) and (v, x)
                    w_idx = -1
                    # Optimization: we need the index of 'neighbor' in tour. 
                    # For small n, .index() is okay, but a pos map is better.
                    # However, since we modify the tour, we'd need to update the map.
                    # Given n=300, tour.index is fast enough.
                    w_idx = tour.index(neighbor)
                    x_idx = (w_idx + 1) % n
                    w, x = tour[w_idx], tour[x_idx]
                    
                    if w == v or x == u:
                        continue
                    
                    # 2-opt cost
                    delta = (dist_matrix[u, w] + dist_matrix[v, x]) - (dist_matrix[u, v] + dist_matrix[w, x])
                    if delta < -1e-9:
                        # Reverse segment between v and w
                        if u_idx < w_idx:
                            tour[u_idx+1:w_idx+1] = reversed(tour[u_idx+1:w_idx+1])
                        else:
                            # Wrap around case
                            part = tour[u_idx+1:] + tour[:w_idx+1]
                            part.reverse()
                            split = n - (u_idx + 1)
                            tour[u_idx+1:] = part[:split]
                            tour[:w_idx+1] = part[split:]
                        
                        best_len += delta
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        node_improved = True
                        improved = True
                        break
                
                if node_improved: continue

                # 2.5-opt (Node Insertion) using neighbor list
                # Try moving node v to a new position after neighbor
                rem_u, rem_v, rem_w = tour[(i-1)%n], tour[i], tour[(i+1)%n]
                removal_gain = dist_matrix[rem_u, rem_w] - (dist_matrix[rem_u, rem_v] + dist_matrix[rem_v, rem_w])
                
                for neighbor in neighbors[rem_v]:
                    ins_a = neighbor
                    ins_a_idx = tour.index(ins_a)
                    ins_b_idx = (ins_a_idx + 1) % n
                    ins_b = tour[ins_b_idx]
                    
                    if ins_a == rem_u or ins_a == rem_v: continue
                    
                    insertion_cost = (dist_matrix[ins_a, rem_v] + dist_matrix[rem_v, ins_b]) - dist_matrix[ins_a, ins_b]
                    if removal_gain + insertion_cost < -1e-9:
                        node = tour.pop(i)
                        new_ins_idx = tour.index(ins_a)
                        tour.insert(new_ins_idx + 1, node)
                        
                        best_len += (removal_gain + insertion_cost)
                        dlb[rem_u] = dlb[rem_v] = dlb[rem_w] = dlb[ins_a] = dlb[ins_b] = False
                        node_improved = True
                        improved = True
                        break
                
                if not node_improved:
                    dlb[tour[i]] = True
            
            if time.time() - start_time > time_limit * 0.8:
                break
        return tour, best_len

    def double_bridge_kick(tour):
        if n < 8: return tour[:]
        pos = sorted(random.sample(range(n), 4))
        a, b, c, d = pos
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial solution
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = local_search(current_tour, current_len)
    
    best_tour = list(current_tour)
    best_len = current_len

    # ILS Loop
    while time.time() - start_time < time_limit * 0.92:
        new_tour = double_bridge_kick(current_tour)
        new_len = get_tour_length(new_tour)
        new_tour, new_len = local_search(new_tour, new_len)
        
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if current_len < best_len:
                best_len = current_len
                best_tour = list(current_tour)
        elif random.random() < 0.02: # Small probability to accept worse
            current_tour = new_tour
            current_len = new_len

    return best_tour
