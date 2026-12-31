import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n <= 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(((points[:, np.newaxis, :] - points[np.newaxis, :, :]) ** 2).sum(axis=2))

    # Initial Tour: Nearest Neighbor
    tour = [0]
    unvisited = list(range(1, n))
    curr = 0
    while unvisited:
        dists = dist_matrix[curr, unvisited]
        nn_idx = np.argmin(dists)
        curr = unvisited.pop(nn_idx)
        tour.append(curr)
    
    tour = np.array(tour)
    
    def get_length(t):
        return dist_matrix[t[:-1], t[1:]].sum() + dist_matrix[t[-1], t[0]]

    def local_search(tour, best_len, deadline):
        n = len(tour)
        improved = True
        while improved:
            improved = False
            if time.time() > deadline:
                break
            
            # 1. Vectorized 2-opt
            for i in range(n):
                if time.time() > deadline: break
                i_node = tour[i]
                i_next = tour[(i + 1) % n]
                
                # Check all j such that edges (i, i+1) and (j, j+1) are swapped
                # New edges: (i, j) and (i+1, j+1)
                # To avoid reversing the whole tour, we pick a range
                js = np.arange(i + 2, i + n - 1) % n
                j_nodes = tour[js]
                j_nexts = tour[(js + 1) % n]
                
                gains = (dist_matrix[i_node, j_nodes] + dist_matrix[i_next, j_nexts]) - \
                        (dist_matrix[i_node, i_next] + dist_matrix[j_nodes, j_nexts])
                
                best_j_idx = np.argmin(gains)
                if gains[best_j_idx] < -1e-7:
                    j = js[best_j_idx]
                    # Reverse segment between i+1 and j
                    if i + 1 < j:
                        tour[i+1:j+1] = tour[i+1:j+1][::-1]
                    else:
                        # Wrap around case
                        part = np.concatenate((tour[i+1:], tour[:j+1]))[::-1]
                        split = n - (i + 1)
                        tour[i+1:] = part[:split]
                        tour[:j+1] = part[split:]
                    best_len += gains[best_j_idx]
                    improved = True
            
            if improved: continue

            # 2. Vectorized 1-node insertion (Or-opt)
            for i in range(n):
                if time.time() > deadline: break
                # Node to move
                node_idx = i
                prev_idx = (i - 1) % n
                next_idx = (i + 1) % n
                
                u, v, w = tour[prev_idx], tour[node_idx], tour[next_idx]
                removal_gain = dist_matrix[u, v] + dist_matrix[v, w] - dist_matrix[u, w]
                
                # Potential insertion points between j and j+1
                # Cannot insert next to itself
                js = np.delete(np.arange(n), [(i-1)%n, i])
                j_nodes = tour[js]
                j_nexts = tour[(js + 1) % n]
                
                insertion_costs = dist_matrix[j_nodes, v] + dist_matrix[v, j_nexts] - dist_matrix[j_nodes, j_nexts]
                gains = insertion_costs - removal_gain
                
                best_j_idx = np.argmin(gains)
                if gains[best_j_idx] < -1e-7:
                    j = js[best_j_idx]
                    node = tour[i]
                    temp_tour = np.delete(tour, i)
                    # Find new insertion index
                    new_j = np.where(temp_tour == tour[j])[0][0]
                    tour = np.insert(temp_tour, (new_j + 1) % len(temp_tour) if (new_j + 1) % len(temp_tour) != 0 else len(temp_tour), node)
                    best_len += gains[best_j_idx]
                    improved = True
                    break
                    
        return tour, best_len

    def double_bridge(tour):
        n = len(tour)
        p = sorted(np.random.choice(n, 4, replace=False))
        a, b, c, d = p[0], p[1], p[2], p[3]
        return np.concatenate((tour[:a], tour[c:d], tour[b:c], tour[a:b], tour[d:]))

    best_tour, best_len = local_search(tour, get_length(tour), start_time + time_limit * 0.3)
    
    # Iterated Local Search
    while time.time() - start_time < time_limit * 0.85:
        perturbed = double_bridge(best_tour)
        p_len = get_length(perturbed)
        candidate_tour, candidate_len = local_search(perturbed, p_len, time.time() + 0.08)
        
        if candidate_len < best_len:
            best_tour, best_len = candidate_tour, candidate_len
            
    return best_tour.tolist()
