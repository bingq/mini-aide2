import numpy as np
import time

def solve(points: np.ndarray, time_limit: float) -> list[int]:
    start_time = time.time()
    n = len(points)
    if n <= 2:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=2))
    
    # Precompute candidate lists (nearest neighbors) to speed up 2-opt
    # For each node, store indices of other nodes sorted by distance
    candidates = []
    for i in range(n):
        # Get indices of nodes sorted by distance to node i, excluding i itself
        cand = np.argsort(dist_matrix[i])
        candidates.append(cand[cand != i])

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
            # Use precomputed distances
            dists = dist_matrix[current]
            next_node = -1
            min_d = float('inf')
            for v in unvisited:
                if dists[v] < min_d:
                    min_d = dists[v]
                    next_node = v
            tour.append(next_node)
            unvisited.remove(next_node)
            current = next_node
        return tour

    def fast_two_opt(tour, current_len, start_t):
        improved = True
        # Don't Look Bits (DLB) optimization
        dlb = np.zeros(n, dtype=bool)
        
        while improved:
            improved = False
            for i in range(n):
                if dlb[tour[i]]:
                    continue
                
                node_i = tour[i]
                node_i_next = tour[(i + 1) % n]
                dist_i_inext = dist_matrix[node_i, node_i_next]
                
                found_improvement = False
                # Only check candidates c that are closer to i than i's current successor
                for node_j in candidates[node_i]:
                    if dist_matrix[node_i, node_j] >= dist_i_inext:
                        break
                    
                    # Find where node_j is in the tour
                    # This is the slow part in Python; we optimize by checking only a few
                    # but for n=300, we can afford a simple index search or a position map
                    j = tour.index(node_j)
                    
                    # 2-opt move: edges (i, i+1) and (j, j+1) -> (i, j) and (i+1, j+1)
                    # This requires j to not be i, i-1, or i+1
                    if j == i or j == (i - 1) % n or j == (i + 1) % n:
                        continue
                    
                    node_j_next = tour[(j + 1) % n]
                    
                    # Delta calculation
                    delta = (dist_matrix[node_i, node_j] + dist_matrix[node_i_next, node_j_next]) - \
                            (dist_i_inext + dist_matrix[node_j, node_j_next])
                    
                    if delta < -1e-9:
                        # Perform the swap
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            # Wrap around case
                            part = (tour[i+1:] + tour[:j+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                        
                        current_len += delta
                        improved = True
                        found_improvement = True
                        dlb[node_i] = dlb[node_i_next] = dlb[node_j] = dlb[node_j_next] = False
                        break
                
                if not found_improvement:
                    dlb[node_i] = True
                
                if time.time() - start_t > time_limit * 0.8:
                    return tour, current_len
        return tour, current_len

    def double_bridge_kick(tour):
        indices = sorted(np.random.choice(range(1, n), 3, replace=False))
        a, b, c = indices
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    current_tour = nearest_neighbor()
    current_len = get_tour_length(current_tour)
    current_tour, current_len = fast_two_opt(current_tour, current_len, start_time)
    
    best_tour = list(current_tour)
    best_len = current_len

    # Iterated Local Search with Simulated Annealing acceptance
    temp = best_len * 0.01 / n # Initial temperature
    cooling = 0.995
    
    while time.time() - start_time < time_limit * 0.92:
        # Perturbation
        kicked_tour = double_bridge_kick(current_tour)
        kicked_len = get_tour_length(kicked_tour)
        
        # Local Search
        new_tour, new_len = fast_two_opt(kicked_tour, kicked_len, start_time)
        
        # Acceptance Criterion
        if new_len < current_len:
            current_tour = new_tour
            current_len = new_len
            if new_len < best_len:
                best_tour = list(new_tour)
                best_len = new_len
        else:
            # SA acceptance
            if np.exp((current_len - new_len) / temp) > np.random.random():
                current_tour = new_tour
                current_len = new_len
        
        temp *= cooling
        if temp < 1e-7:
            temp = best_len * 0.001 / n # Reheat slightly

    return best_tour
