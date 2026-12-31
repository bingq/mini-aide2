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

    def get_tour_length(tour):
        length = 0
        for i in range(n):
            length += dist_matrix[tour[i], tour[(i + 1) % n]]
        return length

    def nearest_neighbor_randomized(n, dist_matrix):
        start_node = random.randint(0, n - 1)
        tour = [start_node]
        unvisited = set(range(n))
        unvisited.remove(start_node)
        while unvisited:
            last = tour[-1]
            # Add some randomness to the greedy choice
            candidates = sorted(list(unvisited), key=lambda x: dist_matrix[last, x])
            # Pick from top 2 candidates if available
            next_node = candidates[0] if (len(candidates) == 1 or random.random() > 0.2) else candidates[1]
            tour.append(next_node)
            unvisited.remove(next_node)
        return tour

    def local_search_2opt(tour, dist_matrix):
        improved = True
        while improved:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    # Current edges: (i-1, i) and (j, j+1)
                    # New edges: (i-1, j) and (i, j+1)
                    a, b = tour[i-1], tour[i]
                    c, d = tour[j], tour[(j+1) % n]
                    
                    if dist_matrix[a, c] + dist_matrix[b, d] < dist_matrix[a, b] + dist_matrix[c, d]:
                        tour[i:j+1] = tour[i:j+1][::-1]
                        improved = True
            if time.time() - start_time > time_limit - 0.1:
                break
        return tour

    def local_search_reinsertion(tour, dist_matrix):
        improved = True
        while improved:
            improved = False
            for i in range(n):
                node = tour[i]
                prev_node = tour[(i - 1) % n]
                next_node = tour[(i + 1) % n]
                
                # Cost of removing node
                remove_cost = dist_matrix[prev_node, node] + dist_matrix[node, next_node] - dist_matrix[prev_node, next_node]
                
                for j in range(n - 1):
                    if j == i or j == (i - 1) % n:
                        continue
                    
                    # Cost of inserting node between tour[j] and tour[j+1]
                    u, v = tour[j], tour[(j + 1) % n]
                    insert_gain = dist_matrix[u, node] + dist_matrix[node, v] - dist_matrix[u, v]
                    
                    if insert_gain < remove_cost:
                        # Perform reinsertion
                        val = tour.pop(i)
                        # Adjust index after pop
                        new_pos = j + 1 if j < i else j
                        tour.insert(new_pos % len(tour), val)
                        improved = True
                        break
                if improved: break
            if time.time() - start_time > time_limit - 0.1:
                break
        return tour

    def double_bridge_perturbation(tour):
        # 4-opt move that is not reachable by 2-opt
        size = len(tour)
        p = size // 4
        a, b, c = sorted(random.sample(range(1, size), 3))
        return tour[:a] + tour[c:] + tour[b:c] + tour[a:b]

    # Initial solution
    best_tour = nearest_neighbor_randomized(n, dist_matrix)
    best_tour = local_search_2opt(best_tour, dist_matrix)
    best_tour = local_search_reinsertion(best_tour, dist_matrix)
    best_length = get_tour_length(best_tour)

    # Iterated Local Search
    while time.time() - start_time < time_limit - 0.1:
        current_tour = double_bridge_perturbation(best_tour[:])
        current_tour = local_search_2opt(current_tour, dist_matrix)
        current_tour = local_search_reinsertion(current_tour, dist_matrix)
        current_length = get_tour_length(current_tour)
        
        if current_length < best_length:
            best_tour = current_tour
            best_length = current_length

    return best_tour
