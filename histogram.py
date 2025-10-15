from __future__ import annotations

from threading import Thread
from typing import Iterable, List
import math


def _validate_args(data: Iterable[float], low: float, high: float, n_bins: int) -> None:
    if n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")
    if high <= low:
        raise ValueError("high must be greater than low")
    # Touch data length to ensure it's indexable; convert to list if it's a one-shot iterator
    # but avoid copying if it's already a list/tuple
    if not hasattr(data, "__len__") or not hasattr(data, "__getitem__"):
        raise TypeError("data must be a sequence (supports len and indexing)")


def _compute_bin_index(x: float, low: float, high: float, n_bins: int, scale: float) -> int | None:
    """
    Map a single value x to a histogram bin index, or None if out of [low, high].

    Bins are [low + k*w, low + (k+1)*w) for k in [0, n_bins-2], and the last bin is
    [low + (n_bins-1)*w, high] to include the right boundary at 'high'.
    """
    if x < low or x > high:
        return None
    if x == high:
        return n_bins - 1
    # Use scale to avoid repeated division; clamp for potential FP rounding
    idx = int((x - low) * scale)
    if idx < 0:
        return None
    if idx >= n_bins:
        # Can happen due to FP error when x is extremely close to 'high'
        idx = n_bins - 1
    return idx


def histogram_serial(data: List[float], low: float, high: float, n_bins: int) -> List[int]:
    """
    Compute histogram counts for 'data' using 'n_bins' in range [low, high].

    - All bins are half-open on the right [a, b), except the last bin which includes 'high'.
    - Values outside [low, high] are ignored.
    """
    _validate_args(data, low, high, n_bins)
    results = [0] * n_bins
    width = (high - low) / n_bins
    scale = 1.0 / width  # equals n_bins / (high - low)

    for value in data:
        idx = _compute_bin_index(value, low, high, n_bins, scale)
        if idx is not None:
            results[idx] += 1
    return results


def histogram_parallel(
    data: List[float], low: float, high: float, n_bins: int, n_threads: int
) -> List[int]:
    """
    Parallel histogram using Python threads with per-thread local accumulation
    followed by a single reduce in the main thread (no locks in the hot path).

    Note: Python's GIL may limit CPU-bound speed-ups with threads, but this
    implementation adheres to the requested threading model.
    """
    _validate_args(data, low, high, n_bins)
    if n_threads <= 0:
        raise ValueError("n_threads must be a positive integer")

    n = len(data)
    if n == 0:
        return [0] * n_bins

    width = (high - low) / n_bins
    scale = 1.0 / width

    # Split into roughly equal contiguous chunks
    chunk_size = math.ceil(n / n_threads)
    num_workers = math.ceil(n / chunk_size)

    partials: List[List[int] | None] = [None] * num_workers
    threads: List[Thread] = []

    def worker(worker_index: int, start: int, end: int) -> None:
        local = [0] * n_bins
        # Local references for speed in Python loops
        local_append = local.__setitem__
        _compute = _compute_bin_index
        for i in range(start, end):
            idx = _compute(data[i], low, high, n_bins, scale)
            if idx is not None:
                # Use __setitem__ form to avoid attribute lookup inside loop would be micro-optim
                # but keep clarity: local[idx] += 1
                local[idx] += 1
        partials[worker_index] = local

    for worker_index in range(num_workers):
        start = worker_index * chunk_size
        end = min(n, start + chunk_size)
        if start >= end:
            # Should not occur due to math above, but guard anyway
            partials[worker_index] = [0] * n_bins
            continue
        t = Thread(target=worker, args=(worker_index, start, end), daemon=False)
        threads.append(t)
        t.start()

    for t in threads:
        t.join()

    # Reduce partials in main thread
    results = [0] * n_bins
    for local in partials:
        if local is None:
            continue
        for i in range(n_bins):
            results[i] += local[i]
    return results


if __name__ == "__main__":
    # Quick self-test using the given example
    example = [0.1, 0.2, 0.4, 0.2, 0.4, 0.9, 0.2, 0.1]
    expected = [0, 2, 3, 0, 2, 0, 0, 0, 0, 1]
    s = histogram_serial(example, 0.0, 1.0, 10)
    p = histogram_parallel(example, 0.0, 1.0, 10, 4)
    print("serial:", s)
    print("parallel:", p)
    assert s == expected, f"serial mismatch: {s} != {expected}"
    assert p == expected, f"parallel mismatch: {p} != {expected}"
    print("Example OK")
