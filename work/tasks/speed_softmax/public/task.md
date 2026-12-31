# Task: speed up `softmax`

Improve `solution.py`, which defines

    softmax(Z) -> row-wise softmax of a 2-D array (each row sums to 1), numerically stable

Make it as fast as possible while returning the same result. Metric (higher is better): the
speedup of your function over the original implementation, timed on the benchmark input in
`bench.npz` (best of several runs); results must match the original on that input (np.allclose,
rtol 1e-5). An incorrect result or an error scores 0. The final solution is timed the same way.
Only numpy and the Python standard library are available.
