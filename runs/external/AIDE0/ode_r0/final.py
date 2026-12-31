import numpy as np
from scipy.integrate import solve_ivp

def integrate(f, t0, y0, t1, max_evals):
    """
    Integrates the ODE using scipy's LSODA solver with an aggressive tolerance heuristic
    and a derivative-based Taylor expansion fallback to handle budget exhaustion.
    """
    if t0 == t1:
        return np.array(y0, dtype=float)

    # State tracking for the evaluation budget and extrapolation
    state = {
        'count': 0,
        'last_y': np.array(y0, dtype=float),
        'last_t': float(t0),
        'last_f': np.zeros_like(y0, dtype=float)
    }

    # Use a minimal safety margin.
    effective_max_evals = max_evals - 1

    def wrapped_f(t, y):
        if state['count'] >= effective_max_evals:
            raise StopIteration("Budget Exceeded")
        
        state['count'] += 1
        dy = f(t, y)
        # Store current state and derivative for Taylor expansion if budget is hit
        state['last_t'], state['last_y'], state['last_f'] = t, y, dy
        return dy

    # Aggressive tolerance heuristic to maximize budget utilization.
    # Slightly more aggressive than n012 to utilize remaining budget.
    log_evals = np.log10(max(max_evals, 1))
    target_rtol = 10**(-(log_evals * 2.25 + 1.6))
    target_rtol = max(target_rtol, 1e-13)
    # atol is set slightly tighter than rtol to handle small state values.
    target_atol = target_rtol * 0.1

    try:
        sol = solve_ivp(
            wrapped_f,
            (t0, t1),
            y0,
            method='LSODA',
            rtol=target_rtol,
            atol=target_atol,
            # Providing a reasonable first step helps the solver start efficiently.
            first_step=min(abs(t1 - t0) / 10, abs(t1 - t0) * 5 / max_evals) if max_evals > 20 else None
        )
        # If the solver reaches t1 successfully
        return sol.y[:, -1]
    except StopIteration:
        # If budget is hit, use a first-order Taylor expansion: y(t1) approx y_last + f_last * (t1 - t_last)
        # This is generally more accurate than linear extrapolation between two points.
        dt = t1 - state['last_t']
        return state['last_y'] + state['last_f'] * dt
    except Exception:
        # Fallback for other potential solver errors
        return state['last_y']
