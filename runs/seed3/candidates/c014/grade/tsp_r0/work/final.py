import numpy as np
import time
import random

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    coords = points.astype(np.float64)
    dist_mat = np.sqrt(np.sum((coords[:, np.newaxis, :] - coords[np.newaxis, :, :])**2, axis=-1))

    def get_nn_tour(start_node):
        tour = [start_node]
        unvisited = np.ones(n, dtype=bool)
        unvisited[start_node] = False
        curr = start_node
        for _ in range(n - 1):
            dists = dist_mat[curr]
            dists_masked = np.where(unvisited, dists, 1e18)
            nxt = np.argmin(dists_masked)
            tour.append(int(nxt))
            unvisited[nxt] = False
            curr = nxt
        return tour

    def local_search_enhanced(tour, end_time):
        """2-opt and Or-opt (1, 2, 3 node reinsertion) with DLB."""
        tour = list(tour)
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            if time.time() > end_time:
                break
            
            for i in range(n):
                if dlb[tour[i]]:
                    continue
                
                node_improved = False
                # 1. 2-opt moves
                u_idx, v_idx = i, (i + 1) % n
                u, v = tour[u_idx], tour[v_idx]
                
                for j in range(i + 2, i + n - 1):
                    w_idx, x_idx = j % n, (j + 1) % n
                    w, x = tour[w_idx], tour[x_idx]
                    if dist_mat[u, w] + dist_mat[v, x] < dist_mat[u, v] + dist_mat[w, x] - 1e-9:
                        if i + 1 < w_idx:
                            tour[i+1 : w_idx+1] = reversed(tour[i+1 : w_idx+1])
                        else:
                            seg = (tour[i+1:] + tour[:w_idx+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = seg[:split]
                            tour[:w_idx+1] = seg[split:]
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        node_improved = improved = True
                        break
                
                if node_improved: continue

                # 2. Or-opt (1, 2, 3 node reinsertion)
                for length in [1, 2, 3]:
                    if n <= length + 2: continue
                    
                    # Segment: tour[i : i+length]
                    # For simplicity, we only consider segments that don't wrap in the current list
                    # Since the tour is circular, any segment can be represented without wrap by rotating
                    if i + length > n: continue 
                    
                    nodes = tour[i : i+length]
                    p_idx, s_idx = (i - 1) % n, (i + length) % n
                    p, s = tour[p_idx], tour[s_idx]
                    
                    gain_remove = dist_mat[p, s] - (dist_mat[p, nodes[0]] + dist_mat[nodes[-1], s])
                    
                    for j in range(n - length - 1):
                        # Insertion point x, y is relative to tour_without_segment
                        # To avoid complex index mapping, we use a simpler approach:
                        # Try inserting after every node k not in the segment
                        k = (i + length + j) % n
                        x_idx, y_idx = k, (k + 1) % n
                        x, y = tour[x_idx], tour[y_idx]
                        
                        if gain_remove + dist_mat[x, nodes[0]] + dist_mat[nodes[-1], y] - dist_mat[x, y] < -1e-9:
                            # Reconstruct tour
                            if i < x_idx:
                                tour = tour[:i] + tour[i+length:x_idx+1] + nodes + tour[x_idx+1:]
                            else:
                                tour = tour[:x_idx+1] + nodes + tour[x_idx+1:i] + tour[i+length:]
                            
                            dlb[p] = dlb[s] = dlb[x] = dlb[y] = False
                            for node in nodes: dlb[node] = False
                            node_improved = improved = True
                            break
                    if node_improved: break

                if not node_improved:
                    dlb[tour[i]] = True
        return tour

    def get_length(tour):
        return sum(dist_mat[tour[i], tour[(i + 1) % n]] for i in range(n))

    def double_bridge_kick(tour):
        a, b, c = sorted(random.sample(range(1, n), 3))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    best_tour = get_nn_tour(0)
    best_tour = local_search_enhanced(best_tour, start_time + time_limit * 0.3)
    best_len = get_length(best_tour)

    # Iterated Local Search
    limit = start_time + time_limit * 0.95
    curr_tour = list(best_tour)
    no_improve = 0
    
    while time.time() < limit:
        # Perturbation
        kicked = list(curr_tour)
        num_kicks = 1 if no_improve < 20 else 2
        for _ in range(num_kicks):
            kicked = double_bridge_kick(kicked)
            
        candidate = local_search_enhanced(kicked, limit)
        candidate_len = get_length(candidate)
        
        if candidate_len < best_len - 1e-7:
            best_len = candidate_len
            best_tour = list(candidate)
            curr_tour = list(candidate)
            no_improve = 0
        elif candidate_len < best_len + 1e-7:
            curr_tour = list(candidate)
            no_improve += 1
        else:
            no_improve += 1

    return best_tour
