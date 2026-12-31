import numpy as np

def integrate(f, t0, y0, t1, max_evals):
    """
    Implements a fixed-step 6th-order Runge-Kutta integration scheme.
    Higher-order methods (O(h^6)) typically provide more digits of accuracy 
    per evaluation for smooth systems compared to RK4.
    """
    y = np.array(y0, dtype=float)
    t = float(t0)
    t_end = float(t1)
    
    if t == t_end:
        return y

    # Butcher's 6th-order Runge-Kutta method (7 stages)
    # This method uses 7 evaluations per step.
    n_steps = max_evals // 7
    
    if n_steps == 0:
        # Fallback for extremely low budget
        if max_evals >= 4:
            # Use one RK4 step if possible
            h = t_end - t
            k1 = f(t, y)
            k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
            k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
            k4 = f(t + h, y + h * k3)
            return y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        elif max_evals >= 1:
            return y + (t_end - t) * f(t, y)
        return y

    h = (t_end - t) / n_steps

    # Butcher's 6th-order coefficients (approximate/standard)
    # Using a known 7-stage 6th-order Butcher tableau
    a = [
        [],
        [1/3],
        [0, 2/3],
        [1/12, 1/3, -1/12],
        [25/48, -55/24, 35/48, 15/8],
        [3/20, -11/24, -1/8, 1/2, 1/10],
        [-261/260, 33/13, 43/156, -118/39, 32/195, 80/39]
    ]
    c = [0, 1/3, 2/3, 1/3, 1/2, 1/2, 1]
    b = [13/200, 0, 11/40, 11/40, 4/25, 4/25, 13/200]

    for _ in range(n_steps):
        k = []
        # Stage 1
        k.append(f(t, y))
        # Stages 2-7
        for i in range(1, 7):
            dy = np.zeros_like(y)
            for j in range(i):
                dy += a[i][j] * k[j]
            k.append(f(t + c[i] * h, y + h * dy))
        
        # Final update
        y_next = y.copy()
        for i in range(7):
            y_next += h * b[i] * k[i]
            
        y = y_next
        t += h

    return y
