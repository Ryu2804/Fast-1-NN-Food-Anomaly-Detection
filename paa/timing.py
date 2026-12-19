"""Fair wall-clock timing: optional warm-up, cuda synchronize around every clock read, median of repeats."""

import statistics
import time
from collections.abc import Callable
from typing import Any


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def timed(fn: Callable[[], Any], device: str, repeats: int = 3, warmup: Callable[[], Any] | None = None):
    """Run warmup() once (untimed), then fn() `repeats` times. Returns (last result, median s, all times)."""
    if warmup is not None:
        warmup()
        _sync(device)
    times, out = [], None
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        out = fn()
        _sync(device)
        times.append(time.perf_counter() - t0)
    return out, statistics.median(times), times
