from __future__ import annotations

import argparse
import math
import random
import threading
import time
from typing import Iterable, List, Sequence


def _validate_params(low: float, high: float, n_bins: int) -> None:
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    if not (math.isfinite(low) and math.isfinite(high)):
        raise ValueError("low and high must be finite numbers")
    if high <= low:
        raise ValueError("high must be greater than low")


def _compute_bin_index(
    value: float,
    low: float,
    high: float,
    bin_width: float,
    last_bin_index: int,
) -> int | None:
    """Map a value to its histogram bin index.

    Bins are [low + k*w, low + (k+1)*w) for k in [0..n_bins-2] and
    the last bin includes the right edge: [high - w, high].

    Returns None if value is outside [low, high] (with tolerance for high).
    """
    if value < low:
        return None
    if value > high and not math.isclose(value, high, rel_tol=1e-12, abs_tol=1e-12):
        return None

    if value >= high or math.isclose(value, high, rel_tol=1e-12, abs_tol=1e-12):
        return last_bin_index

    # Normal case: half-open interval on the right
    # Guard against negative due to floating point noise
    position = (value - low) / bin_width
    bin_index = int(position)
    if bin_index < 0:
        return None
    if bin_index > last_bin_index:
        return last_bin_index
    return bin_index


def histogram_serial(
    data: Sequence[float], low: float, high: float, n_bins: int
) -> List[int]:
    """Compute histogram counts serially.

    - data: sequence of numeric values
    - low, high: inclusive range endpoints (last bin includes high)
    - n_bins: number of bins

    Returns a list of length n_bins with counts per bin.
    Values outside [low, high] are ignored.
    """
    _validate_params(low, high, n_bins)
    bin_width = (high - low) / n_bins
    last_bin_index = n_bins - 1

    results: List[int] = [0 for _ in range(n_bins)]
    for value in data:
        idx = _compute_bin_index(value, low, high, bin_width, last_bin_index)
        if idx is not None:
            results[idx] += 1
    return results


def histogram_parallel(
    data: Sequence[float],
    low: float,
    high: float,
    n_bins: int,
    n_threads: int,
) -> List[int]:
    """Compute histogram counts using Python threads.

    Each thread accumulates into a private local histogram to minimize contention.
    Final result is the sum of partials. Values outside [low, high] are ignored.
    """
    _validate_params(low, high, n_bins)
    if n_threads <= 0:
        raise ValueError("n_threads must be positive")

    # Fast paths
    if len(data) == 0:
        return [0 for _ in range(n_bins)]
    if n_threads == 1:
        return histogram_serial(data, low, high, n_bins)

    bin_width = (high - low) / n_bins
    last_bin_index = n_bins - 1

    length = len(data)
    chunk_size = (length + n_threads - 1) // n_threads

    partials: List[List[int]] = [[0 for _ in range(n_bins)] for _ in range(n_threads)]
    threads: List[threading.Thread] = []

    def worker(thread_index: int) -> None:
        start = thread_index * chunk_size
        end = min(start + chunk_size, length)
        if start >= end:
            return
        local_hist = partials[thread_index]
        # Local variables for faster lookups in the loop
        _low = low
        _high = high
        _bin_width = bin_width
        _last = last_bin_index
        for i in range(start, end):
            value = data[i]
            idx = _compute_bin_index(value, _low, _high, _bin_width, _last)
            if idx is not None:
                local_hist[idx] += 1

    for t_idx in range(n_threads):
        t = threading.Thread(target=worker, args=(t_idx,), daemon=False)
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # Reduce
    results: List[int] = [0 for _ in range(n_bins)]
    for local_hist in partials:
        for i in range(n_bins):
            results[i] += local_hist[i]
    return results


def _generate_random_data(n: int, low: float, high: float, seed: int | None = 42) -> List[float]:
    if seed is not None:
        random.seed(seed)
    span = high - low
    return [low + span * random.random() for _ in range(n)]


def _benchmark(
    n: int,
    low: float,
    high: float,
    n_bins: int,
    thread_counts: Sequence[int],
) -> None:
    data = _generate_random_data(n, low, high)

    # Warmup
    histogram_serial(data, low, high, n_bins)

    print(f"Data size: {n}, bins: {n_bins}, range: [{low}, {high}]")

    t0 = time.perf_counter()
    serial_counts = histogram_serial(data, low, high, n_bins)
    t1 = time.perf_counter()
    serial_time = t1 - t0
    print(f"Serial: {serial_time:.6f}s")

    for n_threads in thread_counts:
        t2 = time.perf_counter()
        parallel_counts = histogram_parallel(data, low, high, n_bins, n_threads)
        t3 = time.perf_counter()
        parallel_time = t3 - t2
        equal = serial_counts == parallel_counts
        speedup = serial_time / parallel_time if parallel_time > 0 else float("inf")
        print(
            f"Threads={n_threads:2d}  time={parallel_time:.6f}s  speedup={speedup:.3f}  correct={equal}"
        )


def _verify_example() -> None:
    data = [0.1, 0.2, 0.4, 0.2, 0.4, 0.9, 0.2, 0.1]
    low, high, n_bins = 0.0, 1.0, 10
    expected = [0, 2, 3, 0, 2, 0, 0, 0, 0, 1]

    got_serial = histogram_serial(data, low, high, n_bins)
    got_parallel = histogram_parallel(data, low, high, n_bins, n_threads=4)

    print("Example expected:", expected)
    print("Serial result:   ", got_serial)
    print("Parallel result:  ", got_parallel)

    assert got_serial == expected, "Serial implementation does not match expected output"
    assert got_parallel == expected, "Parallel implementation does not match expected output"


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel histogram with threading")
    parser.add_argument("--verify", action="store_true", help="Run the provided example test")
    parser.add_argument("--n", type=int, default=200_000, help="Number of random samples for benchmark")
    parser.add_argument("--low", type=float, default=0.0, help="Lower bound of range")
    parser.add_argument("--high", type=float, default=1.0, help="Upper bound of range")
    parser.add_argument("--bins", type=int, default=50, help="Number of bins")
    parser.add_argument(
        "--threads",
        type=int,
        nargs="*",
        default=[1, 2, 4, 8],
        help="Thread counts to benchmark",
    )

    args = parser.parse_args()

    if args.verify:
        _verify_example()

    _benchmark(args.n, args.low, args.high, args.bins, args.threads)


if __name__ == "__main__":
    main()
