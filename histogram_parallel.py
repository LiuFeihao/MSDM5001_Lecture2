from __future__ import annotations

import argparse
import random
import threading
import time
from typing import Iterable, List, Optional, Sequence


def _validate_args(low: float, high: float, n_bins: int) -> None:
    if n_bins <= 0:
        raise ValueError("n_bins must be positive")
    if high <= low:
        raise ValueError("high must be greater than low")


def _compute_bin_index(value: float, low: float, high: float, n_bins: int, bin_width: float) -> Optional[int]:
    if value < low or value > high:
        return None
    # Floor division maps [low, high) into [0, n_bins), clamping high to last bin
    bin_index = int((value - low) / bin_width)
    if bin_index >= n_bins:
        bin_index = n_bins - 1
    return bin_index


def histogram_serial(data: Sequence[float], low: float, high: float, n_bins: int) -> List[int]:
    """Compute histogram counts serially.

    Bins are [low + i*w, low + (i+1)*w) except the last which includes 'high'.
    Values outside [low, high] are ignored.
    """
    _validate_args(low, high, n_bins)
    bin_width_gpt = (high - low) / n_bins
    results: List[int] = [0 for _ in range(n_bins)]

    for value in data:
        bin_index = _compute_bin_index(value, low, high, n_bins, bin_width_gpt)
        if bin_index is not None:
            results[bin_index] += 1

    return results


def histogram_parallel(
    data: Sequence[float], low: float, high: float, n_bins: int, n_threads: int
) -> List[int]:
    """Compute histogram counts using Python threads.

    Uses per-thread local bins to avoid lock contention, then merges.
    """
    _validate_args(low, high, n_bins)
    if n_threads <= 0:
        raise ValueError("n_threads must be positive")

    data_len = len(data)
    if data_len == 0:
        return [0 for _ in range(n_bins)]

    bin_width_gpt = (high - low) / n_bins

    # Cap thread count to data length to avoid empty threads
    num_threads = min(n_threads, data_len)
    # Chunking with ceiling division
    chunk_size = (data_len + num_threads - 1) // num_threads

    local_histograms: List[List[int]] = [[0 for _ in range(n_bins)] for _ in range(num_threads)]
    threads: List[threading.Thread] = []

    def worker(thread_idx: int, start: int, end: int) -> None:
        local_bins = local_histograms[thread_idx]
        for i in range(start, end):
            value = data[i]
            bin_index = _compute_bin_index(value, low, high, n_bins, bin_width_gpt)
            if bin_index is not None:
                local_bins[bin_index] += 1

    for t_idx in range(num_threads):
        start = t_idx * chunk_size
        end = min(start + chunk_size, data_len)
        if start >= end:
            # No work for this thread index
            continue
        thread = threading.Thread(target=worker, args=(t_idx, start, end), daemon=False)
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

    # Merge
    results: List[int] = [0 for _ in range(n_bins)]
    for local_bins in local_histograms:
        for i in range(n_bins):
            results[i] += local_bins[i]

    return results


# Convenience alias with required signature

def histogram(
    data: Sequence[float], low: float, high: float, n_bins: int, n_threads: int
) -> List[int]:
    return histogram_parallel(data, low, high, n_bins, n_threads)


def _verify_example() -> None:
    data = [0.1, 0.2, 0.4, 0.2, 0.4, 0.9, 0.2, 0.1]
    expected = [0, 2, 3, 0, 2, 0, 0, 0, 0, 1]
    serial_out = histogram_serial(data, low=0.0, high=1.0, n_bins=10)
    parallel_out = histogram_parallel(data, low=0.0, high=1.0, n_bins=10, n_threads=4)
    assert serial_out == expected, f"Serial failed: {serial_out} != {expected}"
    assert parallel_out == expected, f"Parallel failed: {parallel_out} != {expected}"
    print("Example verification passed.")


def _generate_data(
    size: int, low: float, high: float, distribution: str, seed: Optional[int]
) -> List[float]:
    if seed is not None:
        random.seed(seed)
    values: List[float] = []
    if distribution == "uniform":
        for _ in range(size):
            # uniform in [low, high)
            values.append(low + (high - low) * random.random())
    elif distribution == "normal":
        mean = (low + high) / 2.0
        std = (high - low) / 6.0 if high > low else 1.0
        while len(values) < size:
            x = random.gauss(mean, std)
            if low <= x <= high:
                values.append(x)
    else:
        raise ValueError("Unsupported distribution: choose 'uniform' or 'normal'")
    return values


def _benchmark(
    size: int,
    low: float,
    high: float,
    n_bins: int,
    n_threads: int,
    distribution: str,
    seed: Optional[int],
) -> None:
    data = _generate_data(size, low, high, distribution, seed)

    t0 = time.perf_counter()
    serial_counts = histogram_serial(data, low, high, n_bins)
    t1 = time.perf_counter()

    t2 = time.perf_counter()
    parallel_counts = histogram_parallel(data, low, high, n_bins, n_threads)
    t3 = time.perf_counter()

    assert sum(serial_counts) == sum(parallel_counts) == len(data)
    assert serial_counts == parallel_counts

    serial_ms = (t1 - t0) * 1000.0
    parallel_ms = (t3 - t2) * 1000.0
    speedup = serial_ms / parallel_ms if parallel_ms > 0 else float("inf")

    print(f"Data size: {len(data):,}")
    print(f"Bins: {n_bins}, Threads: {n_threads}")
    print(f"Serial:   {serial_ms:8.3f} ms")
    print(f"Parallel: {parallel_ms:8.3f} ms")
    print(f"Speedup:  {speedup:8.2f}x")


def main() -> None:
    parser = argparse.ArgumentParser(description="Threaded histogram benchmark")
    parser.add_argument("--size", type=int, default=100_000, help="Number of data points")
    parser.add_argument("--low", type=float, default=0.0, help="Lower bound of range")
    parser.add_argument("--high", type=float, default=1.0, help="Upper bound of range")
    parser.add_argument("--bins", type=int, default=100, help="Number of bins")
    parser.add_argument("--threads", type=int, default=4, help="Number of threads")
    parser.add_argument(
        "--distribution",
        type=str,
        choices=["uniform", "normal"],
        default="uniform",
        help="Data distribution",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument(
        "--verify-example", action="store_true", help="Run the provided example check and exit"
    )

    args = parser.parse_args()

    if args.verify_example:
        _verify_example()
        return

    _benchmark(
        size=args.size,
        low=args.low,
        high=args.high,
        n_bins=args.bins,
        n_threads=args.threads,
        distribution=args.distribution,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
