import numpy as np

def integrate(f, t0: float, y0: np.ndarray, t1: float, max_evals: int) -> np.ndarray:
    """
    Integrates dy/dt = f(t, y) from t0 to t1 with y(t0) = y0 using a fixed-step 
    5th-order Runge-Kutta method (Cash-Karp) with FSAL property to maximize the 
    evaluation budget.
    """
    if t0 == t1:
        return y0

    # Cash-Karp Butcher Tableau coefficients for a 5th-order RK method
    # a_i: time offsets, c_ij: stage weights, b_i: final step weights
    a = np.array([0, 1/5, 3/10, 3/5, 1, 7/8])
    
    c = [
        [],
        [1/5],
        [3/40, 9/40],
        [3/10, -9/10, 6/5],
        [-11/54, 5/2, -70/27, 35/27],
        [1631/55296, 175/512, 575/13824, 44275/110592, 253/4096]
    ]
    
    # 5th-order weights
    b = np.array([37/378, 0, 250/621, 125/594, 0, 512/1771])
    
    # The Cash-Karp method typically uses 6 stages. 
    # To maximize budget, we calculate the number of steps possible.
    # Each step requires 6 new evaluations, plus 1 initial evaluation.
    if max_evals < 7:
        # Fallback for extremely low budget: simple Euler or midpoint
        if max_evals < 1: return y0
        k1 = f(t0, y0)
        if max_evals < 2: return y0 + (t1 - t0) * k1
        h = (t1 - t0)
        k2 = f(t0 + h, y0 + h * k1)
        return y0 + h * 0.5 * (k1 + k2)

    n_steps = (max_evals - 1) // 6
    h = (t1 - t0) / n_steps
    
    t = t0
    y = y0.astype(float)
    
    # Initial evaluation
    k1 = f(t, y)
    
    for _ in range(n_steps):
        # Stage 2
        k2 = f(t + a[1]*h, y + h*(c[1][0]*k1))
        # Stage 3
        k3 = f(t + a[2]*h, y + h*(c[2][0]*k1 + c[2][1]*k2))
        # Stage 4
        k4 = f(t + a[3]*h, y + h*(c[3][0]*k1 + c[3][1]*k2 + c[3][2]*k3))
        # Stage 5
        k5 = f(t + a[4]*h, y + h*(c[4][0]*k1 + c[4][1]*k2 + c[4][2]*k3 + c[4][3]*k4))
        # Stage 6
        k6 = f(t + a[5]*h, y + h*(c[5][0]*k1 + c[5][1]*k2 + c[5][2]*k3 + c[5][3]*k4 + c[5][4]*k5))
        
        # Update y using 5th-order weights
        y_next = y + h * (b[0]*k1 + b[1]*k2 + b[2]*k3 + b[3]*k4 + b[4]*k5 + b[5]*k6)
        
        # Update t and prepare for next step
        t += h
        y = y_next
        # FSAL: Evaluate k1 for the next step at the new (t, y)
        k1 = f(t, y)
        
    return y
