import numpy as np


def integrate(f, t0, y0, t1, max_evals):
    """Explicit Euler with as many steps as the budget allows."""
    n = max_evals - 1
    h = (t1 - t0) / n
    t, y = t0, np.array(y0, dtype=float)
    for _ in range(n):
        y = y + h * f(t, y)
        t += h
    return y
