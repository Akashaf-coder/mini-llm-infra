"""Summary statistics for latency samples.

Every benchmark reports distribution shape, never just a mean: a single mean
hides the tail latency that matters for serving.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def summarize(samples: Sequence[float]) -> dict[str, float]:
    """Return count/mean/std/min/max/median/p50/p95/p99 for ``samples``.

    ``samples`` are milliseconds (latency) or tokens/second (throughput); the
    function is unit-agnostic.
    """
    if len(samples) == 0:
        raise ValueError("summarize() requires at least one sample")
    values = np.asarray(list(samples), dtype=np.float64)
    return {
        "count": float(values.size),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def percentile(samples: Sequence[float], q: float) -> float:
    if not 0.0 <= q <= 100.0:
        raise ValueError(f"percentile q must be in [0, 100], got {q}")
    if len(samples) == 0:
        raise ValueError("percentile() requires at least one sample")
    return float(np.percentile(np.asarray(samples, dtype=np.float64), q))


def coefficient_of_variation(samples: Sequence[float]) -> float:
    """std/mean; used to flag noisy measurements (CV > 0.15 is suspicious)."""
    stats = summarize(samples)
    if stats["mean"] == 0.0:
        return float("inf")
    return stats["std"] / stats["mean"]
