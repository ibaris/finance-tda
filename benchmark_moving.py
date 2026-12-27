"""Moving diagram benchmark"""
from statistics import median
from time import perf_counter, process_time
import tracemalloc

import numpy as np
import pandas as pd

from copy import copy
from fintda import FinTDA


def measure(label, run, check):
    """Check a warm-up, three timed runs and a separate allocation pass."""
    reference = run()
    elapsed, cpu = [], []
    for _ in range(3):
        start = perf_counter()
        tick = process_time()
        result = run()
        cpu.append(process_time() - tick)
        elapsed.append(perf_counter() - start)
        check(result, reference)
    tracemalloc.start()
    try:
        result = run()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    check(result, reference)
    print(f"{label}: wall {median(elapsed)*1000:.2f} ms, "
          f"CPU {median(cpu)*1000:.2f} ms, Python peak {peak/2**20:.2f} MiB")
    return reference


def reuse_windows(model, width):
    """Run the same implementation with a fresh, bounded diagram cache."""
    trial = copy(model)
    pending = {}
    hits = 0

    class WindowCache:
        def fit_transform(self, points):
            nonlocal hits
            key = (points.shape, points.dtype.str, points.tobytes())
            if key in pending:
                hits += 1
                return pending.pop(key)
            diagrams = model._rips.fit_transform(points)
            pending[key] = diagrams
            # Each iteration visits two windows. The second can recur
            # as the first after width + 1 iterations in compute_moving_dgm.
            if len(pending) > 2 * (width + 1):
                pending.pop(next(iter(pending)))
            return diagrams

    trial._rips = WindowCache()
    result = trial.compute_moving_dgm(windows_size=width)
    if not hits:
        raise ValueError("No repeated windows observed")
    return result


def main():
    returns = pd.DataFrame(
        np.random.default_rng(42).normal(0, 0.01, (64, 3)),
        index=pd.bdate_range("2020-01-01", periods=64),
    )
    model = FinTDA(returns, maxdim=1)
    for width in (8, 16):
        baseline = measure(
            f"width={width} original",
            lambda: model.compute_moving_dgm(windows_size=width),
            pd.testing.assert_series_equal,
        )
        reused = measure(
            f"width={width} reuse", lambda: reuse_windows(model, width),
            pd.testing.assert_series_equal,
        )
        pd.testing.assert_series_equal(baseline, reused)


if __name__ == "__main__":
    main()
