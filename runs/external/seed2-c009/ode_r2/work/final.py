import numpy as np
from scipy.integrate import ode

def integrate(f, t0, y0, t1, max_evals):
    """
    Integrates the ODE dy/dt = f(t, y) from t0 to t1 with a budget of max_evals.
    Uses the LSODA solver with a refined tolerance heuristic and robust budget management.
    """
    # State to track evaluations and progress
    stats = {
        'count': 0,
        'last_y': np.array(y0, dtype=float),
        'last_t': t0
    }

    def wrapped_f(t, y):
        if stats['count'] >= max_evals:
            # Raise an exception to stop the solver immediately
            raise StopIteration
        stats['count'] += 1
        # Update progress in case of interruption
        stats['last_y'] = y
        stats['last_t'] = t
        return f(t, y)

    # Refined heuristic for tolerances:
    # We aim for a balance where the solver uses roughly 70-90% of the budget.
    # If max_evals is small, we must be more lenient.
    log_budget = np.log10(max(max_evals, 1))
    
    # Heuristic: tol = 10^(-(1.15 * log_budget + 5.8))
    # For 100 evals: 10^-8.1
    # For 1000 evals: 10^-9.25
    # For 10000 evals: 10^-10.4
    # This is slightly more conservative than n025 to prevent budget exhaustion.
    tol = 10**(-(1.15 * log_budget + 5.8))
    
    # Bound tolerances to reasonable limits for LSODA
    tol = max(1e-13, min(1e-5, tol))
    
    # Initialize the LSODA solver
    # LSODA is robust for both stiff and non-stiff systems.
    # We set nsteps to max_evals + 100 as a secondary safety.
    solver = ode(wrapped_f).set_integrator(
        'lsoda',
        nsteps=max_evals + 100,
        atol=tol,
        rtol=tol,
        max_order_ns=12,        # Adams-Moulton max order (non-stiff)
        max_order_s=5           # BDF max order (stiff)
    )
    solver.set_initial_value(y0, t0)

    try:
        # Attempt to integrate to t1
        y_final = solver.integrate(t1)
        
        if solver.successful():
            return y_final
        else:
            # If solver stopped without an exception (e.g., internal error)
            # Check if solver.y is valid, otherwise use the last known good state
            if solver.y is not None and not np.any(np.isnan(solver.y)):
                return solver.y
            return stats['last_y']
            
    except StopIteration:
        # Budget exhausted inside wrapped_f.
        # solver.y usually contains the state at the end of the last successful internal step.
        if solver.y is not None and not np.any(np.isnan(solver.y)):
            return solver.y
        return stats['last_y']
    except Exception:
        # Final fallback for any unexpected errors (e.g. numerical instability)
        if hasattr(solver, 'y') and solver.y is not None and not np.any(np.isnan(solver.y)):
            return solver.y
        return stats['last_y']
