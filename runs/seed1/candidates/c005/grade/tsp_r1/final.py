import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis] - points[np.newaxis, :])**2, axis=2))

    # Precompute neighbor list (top k nearest neighbors for each node)
    k_neighbors = min(n - 1, 25)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        length = 0.0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def greedy_tour(start_node):
        tour = [start_node]
        unvisited = set(range(n))
        unvisited.remove(start_node)
        current = start_node
        while unvisited:
            next_node = min(unvisited, key=lambda x: dist_matrix[current, x])
            tour.append(next_node)
            unvisited.remove(next_node)
            current = next_node
        return tour

    # Local Search: 2-opt and Or-opt (Node Re-insertion)
    def local_search(tour):
        best_len = get_tour_length(tour)
        improved = True
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i

        while improved:
            improved = False
            
            # 2-opt moves
            for i in range(n):
                u = tour[i]
                u_next = tour[(i + 1) % n]
                d_u_unext = dist_matrix[u, u_next]
                
                for v in neighbors[u]:
                    j = pos[v]
                    if j == i or j == (i + 1) % n or j == (i - 1) % n:
                        continue
                    
                    v_next = tour[(j + 1) % n]
                    # Current edges: (u, u_next) and (v, v_next)
                    # New edges: (u, v) and (u_next, v_next)
                    delta = (dist_matrix[u, v] + dist_matrix[u_next, v_next]) - \
                            (d_u_unext + dist_matrix[v, v_next])
                    
                    if delta < -1e-9:
                        # Perform 2-opt swap
                        a, b = (i + 1) % n, j
                        if a <= b:
                            tour[a:b+1] = reversed(tour[a:b+1])
                        else:
                            # Wrap around
                            part = (tour[a:] + tour[:b+1])[::-1]
                            split = n - a
                            tour[a:] = part[:split]
                            tour[:b+1] = part[split:]
                        
                        for idx in range(n):
                            pos[tour[idx]] = idx
                        best_len += delta
                        improved = True
                        break
                if improved: break

            if improved: continue

            # Or-opt (Node Re-insertion)
            for i in range(n):
                u = tour[i]
                prev_u = tour[(i - 1) % n]
                next_u = tour[(i + 1) % n]
                
                # Cost of removing u
                removal_gain = dist_matrix[prev_u, u] + dist_matrix[u, next_u] - dist_matrix[prev_u, next_u]
                
                for v_node in neighbors[u]:
                    j = pos[v_node]
                    v = tour[j]
                    v_next = tour[(j + 1) % n]
                    
                    if v == u or v == prev_u or v == next_u:
                        continue
                    
                    # Cost of inserting u between v and v_next
                    insertion_cost = dist_matrix[v, u] + dist_matrix[u, v_next] - dist_matrix[v, v_next]
                    delta = insertion_cost - removal_gain
                    
                    if delta < -1e-9:
                        # Re-insert u
                        node = tour.pop(i)
                        # Adjust j if necessary after pop
                        new_pos = pos[v_node]
                        # If i was before new_pos, the index shifts
                        insert_idx = (new_pos + 1) % n if i > new_pos else new_pos
                        tour.insert(insert_idx, node)
                        
                        for idx in range(n):
                            pos[tour[idx]] = idx
                        best_len += delta
                        improved = True
                        break
                if improved: break
                
        return tour, best_len

    def double_bridge_kick(tour):
        size = n // 4
        if size < 1: return tour[:]
        a, b, c = sorted(np.random.choice(range(1, n-1), 3, replace=False))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    best_tour = greedy_tour(0)
    best_tour, best_len = local_search(best_tour)

    # ILS Loop
    while time.time() - start_time < time_limit * 0.9:
        kicked_tour = double_bridge_kick(best_tour)
        new_tour, new_len = local_search(kicked_tour)
        if new_len < best_len:
            best_tour = new_tour
            best_len = new_len

    return best_tour
