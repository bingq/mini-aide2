import numpy as np

def integrate(f, t0, y0, t1, max_evals):
    """
    Implements a fixed-step 5th-order Dormand-Prince (DP5) integration scheme
    utilizing the FSAL (First Same As Last) property.
    
    DP5 is an efficient Runge-Kutta method. With FSAL, each step after the 
    first one requires only 6 additional evaluations of f.
    """
    y = np.array(y0, dtype=float)
    if t1 == t0 or max_evals <= 0:
        return y

    # Dormand-Prince 5(4) Butcher Tableau coefficients
    # These are the standard coefficients for the DP5 method.
    c2 = 1/5
    c3 = 3/10
    c4 = 4/5
    c5 = 8/9
    c6 = 1.0
    # c7 = 1.0 (FSAL)

    a21 = 1/5
    a31 = 3/40;       a32 = 9/40
    a41 = 44/45;      a42 = -56/15;      a43 = 32/9
    a51 = 19372/6561; a52 = -25360/2187; a53 = 64448/6561; a54 = -212/729
    a61 = 9017/3168;  a62 = -355/33;     a63 = 46732/5247; a64 = 49/176;   a65 = -5103/18656
    a71 = 35/384;     a72 = 0;           a73 = 500/1113;   a74 = 125/192;  a75 = -2187/6784; a76 = 11/84

    # The 5th order solution weights (same as a7 coefficients due to FSAL)
    b1, b2, b3, b4, b5, b6 = a71, a72, a73, a74, a75, a76

    # Budget calculation:
    # 1st step: 1 (initial k1) + 6 (k2..k7) = 7 evals
    # Subsequent steps: 6 evals each (reuse k7 as k1)
    # Total evals for N steps = 1 + 6*N
    if max_evals < 7:
        # Fallback for very low budget
        if max_evals >= 4:
            # RK4: 4 evals per step
            n_steps = max_evals // 4
            h = (t1 - t0) / n_steps
            t = t0
            for _ in range(n_steps):
                k1 = f(t, y)
                k2 = f(t + 0.5*h, y + 0.5*h*k1)
                k3 = f(t + 0.5*h, y + 0.5*h*k2)
                k4 = f(t + h, y + h*k3)
                y = y + (h/6.0) * (k1 + 2*k2 + 2*k3 + k4)
                t += h
            return y
        elif max_evals >= 1:
            # Euler: 1 eval
            return y + (t1 - t0) * f(t0, y)
        return y

    num_steps = (max_evals - 1) // 6
    h = (t1 - t0) / num_steps
    t = t0
    
    # Initial evaluation
    k1 = f(t, y)
    
    for i in range(num_steps):
        # Adjust h for the very last step to handle floating point precision
        if i == num_steps - 1:
            h = t1 - t
            
        k2 = f(t + c2 * h, y + h * (a21 * k1))
        k3 = f(t + c3 * h, y + h * (a31 * k1 + a32 * k2))
        k4 = f(t + c4 * h, y + h * (a41 * k1 + a42 * k2 + a43 * k3))
        k5 = f(t + c5 * h, y + h * (a51 * k1 + a52 * k2 + a53 * k3 + a54 * k4))
        k6 = f(t + c6 * h, y + h * (a61 * k1 + a62 * k2 + a63 * k3 + a64 * k4 + a65 * k5))
        
        # Update y using 5th order weights
        y_next = y + h * (b1 * k1 + b3 * k3 + b4 * k4 + b5 * k5 + b6 * k6)
        
        t += h
        # FSAL: The evaluation at the end of the step (k7) is used as k1 for the next step.
        # Even on the last step, we perform this evaluation to satisfy the budget usage 
        # and maintain the structure, though the result is only strictly needed for the next step.
        k1 = f(t, y_next)
        y = y_next

    return y
