# Task: one-dimensional bin packing

Improve `solution.py`. It must define

    pack(sizes: list[float], capacity: float, time_limit: float) -> list[list[int]]

returning bins as lists of item indices. Every item exactly once; each bin's total size must not
exceed `capacity` (1.0). `time_limit` is 1.0 second; more than 2.0 seconds or an invalid packing
scores 0 for that instance. Metric (higher is better): mean over instances of
ceil(sum(sizes)) / number_of_bins. `public_eval.py` scores 4 public instances; the final solution
is scored on hidden instances. Only numpy and the standard library are guaranteed.
