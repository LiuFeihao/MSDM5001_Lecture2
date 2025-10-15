from __future__ import annotations

import random
import time
from typing import List

from histogram import histogram_serial, histogram_parallel


def run_once(data: List[float], low: float, high: float, n_bins: int, n_threads: int) -> None:
    # Warm-up
    _ = histogram_serial(data, low, high, n_bins)
    _ = histogram_parallel(data, low, high, n_bins, n_threads)

    # Measure serial
    t0 = time.perf_counter()
    s = histogram_serial(data, low, high, n_bins)
    t1 = time.perf_counter()

    # Measure parallel
    t2 = time.perf_counter()
    p = histogram_parallel(data, low, high, n_bins, n_threads)
    t3 = time.perf_counter()

    assert sum(s) == sum(p), "serial and parallel must count same number of in-range elements"
    assert s == p, "serial and parallel histogram results must match"

    serial_ms = (t1 - t0) * 1000.0
    parallel_ms = (t3 - t2) * 1000.0
    speedup = serial_ms / parallel_ms if parallel_ms > 0 else float('inf')

    print(f"n={len(data)}, bins={n_bins}, threads={n_threads}")
    print(f"serial:  {serial_ms:.2f} ms")
    print(f"parallel:{parallel_ms:.2f} ms")
    print(f"speedup: {speedup:.2f}x")


if __name__ == "__main__":
    N = 2_000_000
    low = 0.0
    high = 1.0
    n_bins = 256
    n_threads = 8

    random.seed(0)
    data = [random.random() for _ in range(N)]

    run_once(data, low, high, n_bins, n_threads)
