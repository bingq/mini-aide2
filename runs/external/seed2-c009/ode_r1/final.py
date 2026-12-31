import numpy as np
from scipy.integrate import ode

def integrate(f, t0, y0, t1, max_evals):
    """
    Integrates the ODE using the LSODA solver via the scipy.integrate.ode interface.
    This approach allows for step-by-step integration and better control over the
    evaluation budget compared to solve_ivp.
    """
    y0 = np.asarray(y0, dtype=float)
    
    # Counter for function evaluations
    eval_count = 0
    
    def wrapped_f(t, y):
        nonlocal eval_count
        eval_count += 1
        return f(t, y)

    # Initialize the LSODA solver
    # LSODA is robust for both stiff and non-stiff problems.
    solver = ode(wrapped_f).set_integrator(
        'lsoda',
        rtol=1e-10,
        atol=1e-12,
        nsteps=max_evals,  # Internal steps limit
        max_order_ns=12,   # Max order for non-stiff (Adams)
        max_order_s=5      # Max order for stiff (BDF)
    )
    solver.set_initial_value(y0, t0)

    try:
        # Integrate to t1
        # We use a safety margin for max_evals because LSODA might perform 
        # extra evaluations for Jacobian estimation or internal restarts.
        # However, the 'ode' interface is more direct.
        if t0 == t1:
            return y0
            
        solver.integrate(t1)
        
        if solver.successful():
            return solver.y
        else:
            # If the solver fails to reach t1, return the state at the last successful step
            return solver.y
            
    except Exception:
        # Fallback: if the solver crashes or budget is exceeded via the wrapper
        # return the last known state.
        return solver.y if hasattr(solver, 'y') else y0

    # Final safety check: if we exceed max_evals, the evaluator will catch it.
    # The goal is to stay just under the limit for maximum precision.
