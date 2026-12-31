import numpy as np
import time

def solve(points, time_limit):
    start_time = time.time()
    n = len(points)
    if n < 3:
        return list(range(n))

    # Precompute distance matrix
    dist_matrix = np.sqrt(np.sum((points[:, np.newaxis, :] - points[np.newaxis, :, :])**2, axis=2))
    
    # Precompute neighbor lists (top 30 nearest neighbors is usually sufficient for n=300)
    k_neighbors = min(n - 1, 30)
    neighbors = np.argsort(dist_matrix, axis=1)[:, 1:k_neighbors+1]

    def get_tour_length(tour):
        d = dist_matrix
        return d[tour[:-1], tour[1:]].sum() + d[tour[-1], tour[0]]

    def nearest_neighbor():
        unvisited = [True] * n
        tour = [0]
        unvisited[0] = False
        current = 0
        for _ in range(n - 1):
            best_d = 1e18
            nxt = -1
            # Check neighbor list first
            for neighbor in neighbors[current]:
                if unvisited[neighbor]:
                    nxt = neighbor
                    break
            if nxt == -1:
                # Fallback to all unvisited
                for i in range(n):
                    if unvisited[i]:
                        d = dist_matrix[current, i]
                        if d < best_d:
                            best_d = d
                            nxt = i
            tour.append(nxt)
            unvisited[nxt] = False
            current = nxt
        return tour

    def local_search(tour_list):
        # Use a list for faster insertions/deletions than numpy arrays
        tour = tour_list
        pos = [0] * n
        for i, node in enumerate(tour):
            pos[node] = i
            
        dlb = [False] * n
        improved = True
        
        while improved:
            improved = False
            for i in range(n):
                u = tour[i]
                if dlb[u]:
                    continue
                
                u_next_idx = (i + 1) % n
                v = tour[u_next_idx]
                dist_uv = dist_matrix[u, v]
                found_improvement = False
                
                # 1. 2-opt moves
                for w in neighbors[u]:
                    if dist_matrix[u, w] >= dist_uv:
                        continue
                    j = pos[w]
                    x = tour[(j + 1) % n]
                    if x == u or w == v:
                        continue
                    
                    # 2-opt gain: d(u,v) + d(w,x) > d(u,w) + d(v,x)
                    if dist_matrix[u, w] + dist_matrix[v, x] < dist_uv + dist_matrix[w, x] - 1e-9:
                        # Reverse segment between v and w
                        if i < j:
                            tour[i+1:j+1] = tour[i+1:j+1][::-1]
                        else:
                            # Wrap around case
                            part = (tour[i+1:] + tour[:j+1])[::-1]
                            split = n - (i + 1)
                            tour[i+1:] = part[:split]
                            tour[:j+1] = part[split:]
                        
                        for k in range(n): pos[tour[k]] = k
                        dlb[u] = dlb[v] = dlb[w] = dlb[x] = False
                        found_improvement = True
                        break
                
                if found_improvement:
                    improved = True; continue

                # 2. Or-opt-1, 2, 3 (Relocate segments)
                u_prev = tour[(i - 1) % n]
                for length in [1, 2, 3]:
                    if n <= length + 3: continue
                    
                    # Segment to move starts at tour[i]
                    indices = [(i + k) % n for k in range(length)]
                    nodes = [tour[idx] for idx in indices]
                    v_after = tour[(i + length) % n]
                    
                    old_dist = dist_matrix[u_prev, nodes[0]] + dist_matrix[nodes[-1], v_after]
                    
                    for w in neighbors[nodes[0]]:
                        if w in nodes: continue
                        j = pos[w]
                        x = tour[(j + 1) % n]
                        if x in nodes: continue
                        
                        new_dist = dist_matrix[u_prev, v_after] + dist_matrix[w, nodes[0]] + dist_matrix[nodes[-1], x]
                        if new_dist < old_dist + dist_matrix[w, x] - 1e-9:
                            # Perform relocation
                            # Remove nodes
                            if i + length <= n:
                                del tour[i:i+length]
                            else:
                                # Wrap around removal
                                part1 = n - i
                                del tour[i:]
                                del tour[:length - part1]
                            
                            # Re-calculate position of w
                            for k in range(len(tour)): pos[tour[k]] = k
                            new_pos_w = pos[w]
                            insert_idx = (new_pos_w + 1) % len(tour)
                            if insert_idx == 0:
                                tour.extend(nodes)
                            else:
                                tour[insert_idx:insert_idx] = nodes
                            
                            for k in range(n): pos[tour[k]] = k
                            dlb[u] = dlb[u_prev] = dlb[v_after] = dlb[w] = dlb[x] = False
                            found_improvement = True
                            break
                    if found_improvement: break
                
                if found_improvement:
                    improved = True
                else:
                    dlb[u] = True
        return tour

    def double_bridge_perturb(tour):
        if n < 8: return tour[:]
        cuts = sorted(np.random.choice(range(n), 4, replace=False))
        a, b, c, d = cuts
        return tour[:a] + tour[c:d] + tour[b:c] + tour[a:b] + tour[d:]

    # Initial Solution
    current_tour = nearest_neighbor()
    current_tour = local_search(current_tour)
    best_tour = current_tour[:]
    best_length = get_tour_length(best_tour)

    # Iterated Local Search
    temp = 0.01 * best_length / n
    while time.time() - start_time < time_limit - 0.04:
        new_tour = double_bridge_perturb(current_tour)
        new_tour = local_search(new_tour)
        
        new_length = get_tour_length(new_tour)
        if new_length < best_length:
            best_tour = new_tour[:]
            best_length = new_length
            current_tour = new_tour[:]
        else:
            # Acceptance criteria (Metropolis-like)
            delta = new_length - get_tour_length(current_tour)
            if delta < 0 or (temp > 0 and np.random.random() < np.exp(-delta / temp)):
                current_tour = new_tour[:]
        
        temp *= 0.995

    return best_tour
