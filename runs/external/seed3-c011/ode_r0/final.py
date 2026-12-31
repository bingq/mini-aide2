import numpy as np
from scipy.integrate import ode

class BudgetExceededException(Exception):
    pass

def integrate(f, t0, y0, t1, max_evals):
    if t0 == t1:
        return np.array(y0, dtype=float)

    eval_count = 0
    y0 = np.array(y0, dtype=float)
    
    # Wrapper to track evaluations and enforce budget
    def wrapped_f(t, y):
        nonlocal eval_count
        if eval_count >= max_evals:
            raise BudgetExceededException()
        eval_count += 1
        return f(t, y)

    # Refined heuristic for tolerance:
    # We target a slightly tighter tolerance than n011 to utilize more of the budget.
    # For max_evals=1000, log_tol ~ -8.5 (vs -7.5 in n011).
    log_tol = - (max_evals / 200.0 + 3.5)
    log_tol = max(min(log_tol, -3.0), -13.5)
    tol = 10**log_tol

    # Initialize LSODA solver
    solver = ode(wrapped_f).set_integrator(
        'lsoda',
        atol=tol,
        rtol=tol,
        nsteps=max_evals,
        first_step=0.0  # Let the solver decide the optimal first step
    )
    solver.set_initial_value(y0, t0)

    try:
        # Attempt to integrate to t1
        solver.integrate(t1)
    except BudgetExceededException:
        pass
    except:
        # Fallback for unexpected solver errors (e.g. stiffness issues)
        pass

    # If we haven't reached t1, use the remaining budget for a final bridge step
    if solver.t < t1:
        remaining = max_evals - eval_count
        dt = t1 - solver.t
        
        # If the gap is extremely small, just return current y
        if abs(dt) < 1e-15:
            return solver.y
            
        if remaining >= 2:
            try:
                # Heun's Method (RK2) to bridge the gap
                k1 = f(solver.t, solver.y)
                k2 = f(t1, solver.y + dt * k1)
                eval_count += 2
                return solver.y + (dt / 2.0) * (k1 + k2)
            except:
                # Fallback to Euler if Heun fails
                try:
                    return solver.y + f(solver.t, solver.y) * dt
                except:
                    return solver.y
        elif remaining >= 1:
            try:
                # Euler Step
                return solver.y + f(solver.t, solver.y) * dt
            except:
                return solver.y
        else:
            # No budget left, return last known state
            return solver.y
            
    return solver.y
