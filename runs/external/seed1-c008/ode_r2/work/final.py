import numpy as np

def integrate(f, t0: float, y0: np.ndarray, t1: float, max_evals: int) -> np.ndarray:
    """
    Integrates dy/dt = f(t, y) from t0 to t1 starting at y0 using a fixed-step 
    Dormand-Prince 5th order method (RK45) with FSAL property.
    """
    if t0 == t1:
        return y0

    # Dormand-Prince 5(4) coefficients
    c = np.array([0, 1/5, 3/10, 4/5, 8/9, 1, 1])
    a = [
        [],
        [1/5],
        [3/40, 9/40],
        [44/45, -56/15, 32/9],
        [19372/6561, -25360/2187, 64448/6561, -212/729],
        [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656],
        [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84]
    ]
    # b coefficients for the 5th order solution
    b = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0])

    # With FSAL, each step after the first effectively costs 6 evaluations.
    # Total evals = 1 (initial) + 6 * num_steps
    num_steps = (max_evals - 1) // 6
    if num_steps < 1:
        # Fallback to a single Euler step if budget is extremely tight
        h = t1 - t0
        return y0 + h * f(t0, y0)

    h = (t1 - t0) / num_steps
    t = t0
    y = y0.astype(float)
    
    # Initial evaluation
    k1 = f(t, y)
    
    for _ in range(num_steps):
        k = [None] * 7
        k[0] = k1
        
        # Stages 2 through 6
        for i in range(1, 6):
            dy = np.zeros_like(y)
            for j in range(i):
                dy += a[i][j] * k[j]
            k[i] = f(t + c[i] * h, y + h * dy)
            
        # Stage 7 (FSAL)
        dy7 = np.zeros_like(y)
        for j in range(6):
            dy7 += a[6][j] * k[j]
        k[6] = f(t + h, y + h * dy7)
        
        # Update y using the 5th order formula
        # Note: In DP, the 5th order update is the same as the 7th stage input
        y = y + h * dy7
        t = t + h
        
        # FSAL: k1 for the next step is k7
        k1 = k[6]
        
    return y
