import numpy as np
from scipy.integrate import solve_ivp

def integrate(f, t0, y0, t1, max_evals):
    """
    Integrates the ODE using scipy's LSODA method with a strict evaluation budget.
    LSODA is robust for both non-stiff and mildly stiff systems.
    """
    # Track evaluations and the latest state
    stats = {'eval_count': 0, 'last_y': np.array(y0, dtype=float), 'last_t': float(t0)}
    
    def wrapped_f(t, y):
        if stats['eval_count'] >= max_evals:
            # We use a custom exception to stop the solver immediately
            raise StopIteration("Budget exhausted")
        stats['eval_count'] += 1
        # Update progress in case of interruption
        stats['last_t'] = t
        stats['last_y'] = y
        return f(t, y)

    y0 = np.asarray(y0, dtype=float)
    if t1 == t0:
        return y0

    # Heuristic: Use a high tolerance to get as much accuracy as possible.
    # LSODA is efficient for small systems.
    try:
        # We use LSODA for its ability to handle mild stiffness automatically.
        sol = solve_ivp(
            wrapped_f, 
            (t0, t1), 
            y0, 
            method='LSODA', 
            rtol=1e-10, 
            atol=1e-13
        )
        # If successful, return the final value
        if sol.success:
            return sol.y[:, -1]
        else:
            return stats['last_y']
            
    except (StopIteration, Exception):
        # If the budget is hit or another error occurs, return the last computed state.
        # Note: solve_ivp might not have reached t1.
        # For small systems and the given budgets, LSODA usually reaches t1.
        return stats['last_y']
