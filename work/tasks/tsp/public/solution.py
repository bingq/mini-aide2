import numpy as np


def solve(points, time_limit):
    """Nearest-neighbour tour."""
    n = len(points)
    left = set(range(1, n))
    tour = [0]
    while left:
        last = points[tour[-1]]
        nxt = min(left, key=lambda j: (points[j][0] - last[0]) ** 2 + (points[j][1] - last[1]) ** 2)
        tour.append(nxt)
        left.remove(nxt)
    return tour
