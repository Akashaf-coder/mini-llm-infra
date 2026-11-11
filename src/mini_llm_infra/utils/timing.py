"""Timing utilities.

Two timing paths exist because wall-clock timing around asynchronous CUDA work is
meaningless:

* CPU / MPS: ``time.perf_counter`` with an explicit ``synchronize`` before and
  after the measured region.
* CUDA: ``torch.cuda.Event`` pairs, which measure device-side elapsed time and
  are unaffected by host launch overhead.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from mini_llm_infra.utils.device import synchronize


def time_callable(fn: Callable[[], Any], device: torch.device | str = "cpu") -> float:
    """Run ``fn`` once and return elapsed milliseconds including sync."""
    synchronize(device)
    start = time.perf_counter()
    fn()
    synchronize(device)
    return (time.perf_counter() - start) * 1e3


def measure_cuda_events(
    fn: Callable[[], Any],
    *,
    warmup: int = 10,
    iters: int = 30,
    device: torch.device | str = "cuda",
) -> list[float]:
    """Measure ``fn`` with CUDA events; returns one latency (ms) per iteration."""
    device = torch.device(device)
    if device.type != "cuda":
        raise RuntimeError("measure_cuda_events requires a CUDA device")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(device)

    latencies: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        latencies.append(start.elapsed_time(end))
    return latencies


@dataclass
class Timer:
    """Context manager returning elapsed milliseconds after synchronisation."""

    device: torch.device | str = "cpu"
    elapsed_ms: float = 0.0

    def __enter__(self) -> Timer:
        synchronize(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        synchronize(self.device)
        self.elapsed_ms = (time.perf_counter() - self._start) * 1e3


def measure_repeated(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iters: int,
    device: torch.device | str = "cpu",
) -> list[float]:
    """Warm up then measure ``fn`` ``iters`` times, returning ms per iteration."""
    device = torch.device(device)
    if warmup < 0 or iters < 1:
        raise ValueError(f"invalid warmup={warmup} iters={iters}")
    if device.type == "cuda":
        return measure_cuda_events(fn, warmup=warmup, iters=iters, device=device)
    for _ in range(warmup):
        fn()
    synchronize(device)
    latencies: list[float] = []
    for _ in range(iters):
        latencies.append(time_callable(fn, device))
    return latencies


def time_sequence(fns: Sequence[Callable[[], Any]], device: torch.device | str = "cpu") -> float:
    """Time a sequence of calls as one region (e.g. one full generation)."""
    synchronize(device)
    start = time.perf_counter()
    for fn in fns:
        fn()
    synchronize(device)
    return (time.perf_counter() - start) * 1e3
