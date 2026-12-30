"""
Moving diagram benchmark
========================
*Created on 2026-12-27 by eps19370418*
*Copyright (C) 2026*
*For COPYING and LICENSE details, please refer to the LICENSE file*

Compare the time and peak traced memory needed to compute moving Wasserstein
distances with and without reuse of persistence diagrams. Both variants use
the same synthetic returns and must agree on distances and dates.
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable
from copy import copy
from statistics import median
from time import perf_counter, process_time
from typing import TypeVar

import numpy as np
import pandas as pd

from fintda import FinTDA

_Result = TypeVar("_Result")


def measure(
    label: str,
    run: Callable[[], _Result],
    check: Callable[[_Result, _Result], None],
) -> _Result:
    """Measure a calculation and check each result against an untimed warm-up.

    Parameters
    ----------
    label : str
        Prefix for the printed measurements.
    run : Callable[[], _Result]
        Calculation to call once for the reference, three times for timing
        and once more to measure peak memory.
    check : Callable[[_Result, _Result], None]
        Called as ``check(result, reference)`` after each measured run, outside
        the measurement. It must raise on a mismatch. Its return value is ignored.

    Returns
    -------
    _Result
        The warm-up result for comparison with other benchmark variants.

    Notes
    -----
    The report gives median wall time and median process CPU time in
    milliseconds across the three timed calls, including any progress output.
    The separate pass reports the peak in MiB from ``tracemalloc``, which
    can miss native allocations. It stops tracing even if tracing was
    already active.

    """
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
    print(
        f"{label}: wall {median(elapsed) * 1000:.2f} ms, "
        f"CPU {median(cpu) * 1000:.2f} ms, Python peak {peak / 2**20:.2f} MiB"
    )
    return reference


def reuse_windows(model: FinTDA, width: int) -> pd.Series:
    """Compute moving distances with a fresh, bounded cache of persistence diagrams.

    Parameters
    ----------
    model : FinTDA
        Model whose returns and Rips transformer are shared with a shallow
        copy. Only the copy uses the cache.
    width : int
        Number of observations per full window. The moving calculation
        requires at least ``2 * width`` rows of returns.

    Returns
    -------
    pd.Series
        Wasserstein distances between zero-dimensional persistence diagrams,
        indexed by the date in the gap between each pair of windows.

    Raises
    ------
    ValueError
        If the run finishes without reusing any cached diagrams.

    Notes
    -----
    The second window can recur as the first ``width + 1`` steps later.
    The cache retains at most ``2 * (width + 1)`` entries and removes each
    matching entry on use.

    """
    trial = copy(model)
    pending = {}
    hits = 0

    class WindowCache:
        """Store diagrams for one reuse and evict the oldest entry on overflow."""

        def fit_transform(self, points: np.ndarray) -> list[np.ndarray]:
            """Retrieve the diagrams for a window or compute and store them.

            Parameters
            ----------
            points : np.ndarray
                Window of returns with one row per observation and one column
                per asset. A match requires identical shape, dtype string and
                bytes in C order.

            Returns
            -------
            list[np.ndarray]
                One array of birth and death pairs per homology dimension,
                starting at dimension zero.

            """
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


def main() -> None:
    """Benchmark both variants on 64 business days of seeded returns for three assets.

    Print measurements for windows of 8 and 16 observations. For each width,
    check repeated runs against their own warm-up and compare the two warm-up
    series. A mismatch in distances or date indices raises ``AssertionError``.
    """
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
            f"width={width} reuse",
            lambda: reuse_windows(model, width),
            pd.testing.assert_series_equal,
        )
        pd.testing.assert_series_equal(baseline, reused)


if __name__ == "__main__":
    main()
