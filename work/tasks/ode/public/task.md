# Task: ODE integration with a fixed evaluation budget

Improve `solution.py`. It must define

    integrate(f, t0: float, y0: numpy.ndarray, t1: float, max_evals: int) -> numpy.ndarray

returning an approximation of y(t1) for dy/dt = f(t, y), y(t0) = y0. Each call of `f` counts;
more than `max_evals` calls raises an exception and scores 0 for that problem. Problems are small
nonlinear systems (2 to 3 variables), some mildly stiff. Metric (higher is better): mean over
problems of digits of accuracy, -log10(relative error at t1), capped at 12. `public_eval.py`
scores 4 public problems; the final solution is scored on hidden problems of the same kinds with
different parameters. numpy and scipy are available.
