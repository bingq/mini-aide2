# Task: Euclidean travelling salesman

Improve `solution.py`. It must define

    solve(points: numpy.ndarray of shape (n, 2), time_limit: float) -> list[int]

returning a tour: a permutation of range(n). The tour is closed (returns to the start).
Points are uniform in the unit square, n between 100 and 300. `time_limit` is 1.0 second; a call
that takes more than 2.0 seconds, or returns an invalid tour, scores 0 for that instance.

Metric (higher is better): mean over instances of reference_length / tour_length, where the
reference is a strong tour computed offline. The public evaluator (`public_eval.py`) scores
4 public instances. The final solution is scored on different, hidden instances.
Only numpy and the Python standard library are guaranteed.
