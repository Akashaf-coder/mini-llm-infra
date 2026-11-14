"""Reproducible workloads.

A workload is a list of requests plus arrival offsets.  Everything is generated
from a seed so a report can be replayed exactly:

* ``fixed``  -- identical prompt/output lengths (synthetic throughput ceiling);
* ``uniform``-- prompt and output lengths drawn uniformly from a range;
* ``mixed``  -- two populations (short and long) mixed 1:1, which is what exposes
  head-of-line blocking and padding waste;
* ``burst``  -- a large batch arriving at t=0, then a trickle (queue pressure).

Arrivals are expressed in milliseconds relative to experiment start.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class WorkloadRequest:
    """One synthetic request."""

    prompt_token_ids: list[int]
    arrival_ms: float
    max_new_tokens: int
    label: str = ""

    @property
    def prompt_len(self) -> int:
        return len(self.prompt_token_ids)


@dataclass
class Workload:
    """A reproducible request trace."""

    name: str
    requests: list[WorkloadRequest]
    seed: int = 0
    metadata: dict[str, object] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.requests)

    @property
    def total_prompt_tokens(self) -> int:
        return sum(request.prompt_len for request in self.requests)

    @property
    def total_output_tokens(self) -> int:
        return sum(request.max_new_tokens for request in self.requests)

    def describe(self) -> dict[str, object]:
        prompt_lengths = [request.prompt_len for request in self.requests]
        outputs = [request.max_new_tokens for request in self.requests]
        return {
            "name": self.name,
            "num_requests": len(self.requests),
            "seed": self.seed,
            "prompt_len_min": min(prompt_lengths) if prompt_lengths else 0,
            "prompt_len_max": max(prompt_lengths) if prompt_lengths else 0,
            "prompt_len_mean": float(np.mean(prompt_lengths)) if prompt_lengths else 0.0,
            "output_len_min": min(outputs) if outputs else 0,
            "output_len_max": max(outputs) if outputs else 0,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_output_tokens": self.total_output_tokens,
            **self.metadata,
        }


def _prompt_ids(rng: np.random.Generator, length: int, vocab_size: int) -> list[int]:
    if length <= 0:
        raise ValueError(f"prompt length must be positive, got {length}")
    if vocab_size <= 2:
        raise ValueError(f"vocab_size must be > 2, got {vocab_size}")
    # Token 0 is reserved as padding inside the engine, so start at 1.
    return rng.integers(1, vocab_size, size=length).tolist()


def fixed_workload(
    *,
    num_requests: int,
    prompt_len: int,
    output_len: int,
    vocab_size: int = 32000,
    seed: int = 0,
    arrival_ms: float = 0.0,
) -> Workload:
    """All requests identical in shape (the controlled baseline)."""
    rng = np.random.default_rng(seed)
    requests = [
        WorkloadRequest(
            prompt_token_ids=_prompt_ids(rng, prompt_len, vocab_size),
            arrival_ms=arrival_ms,
            max_new_tokens=output_len,
            label="fixed",
        )
        for _ in range(num_requests)
    ]
    return Workload(name="fixed", requests=requests, seed=seed)


def uniform_workload(
    *,
    num_requests: int,
    prompt_len_range: tuple[int, int],
    output_len_range: tuple[int, int],
    vocab_size: int = 32000,
    seed: int = 0,
    arrival_ms: float = 0.0,
) -> Workload:
    """Uniformly random shapes; still fully determined by the seed."""
    rng = np.random.default_rng(seed)
    requests = []
    for _ in range(num_requests):
        prompt_len = int(rng.integers(prompt_len_range[0], prompt_len_range[1] + 1))
        output_len = int(rng.integers(output_len_range[0], output_len_range[1] + 1))
        requests.append(
            WorkloadRequest(
                prompt_token_ids=_prompt_ids(rng, prompt_len, vocab_size),
                arrival_ms=arrival_ms,
                max_new_tokens=output_len,
                label="uniform",
            )
        )
    return Workload(name="uniform", requests=requests, seed=seed)


def mixed_workload(
    *,
    num_requests: int,
    short: tuple[int, int] = (32, 64),
    long: tuple[int, int] = (512, 1024),
    output_len: int = 32,
    vocab_size: int = 32000,
    seed: int = 0,
    arrival_ms: float = 0.0,
) -> Workload:
    """Half short, half long prompts -- the head-of-line-blocking probe."""
    rng = np.random.default_rng(seed)
    requests = []
    for index in range(num_requests):
        is_long = index % 2 == 1
        bounds = long if is_long else short
        prompt_len = int(rng.integers(bounds[0], bounds[1] + 1))
        requests.append(
            WorkloadRequest(
                prompt_token_ids=_prompt_ids(rng, prompt_len, vocab_size),
                arrival_ms=arrival_ms,
                max_new_tokens=output_len,
                label="long" if is_long else "short",
            )
        )
    return Workload(name="mixed", requests=requests, seed=seed)


def poisson_arrivals(
    *,
    num_requests: int,
    mean_interval_ms: float,
    seed: int = 0,
) -> list[float]:
    """Exponential inter-arrival times (a Poisson process), seeded."""
    if mean_interval_ms < 0:
        raise ValueError(f"mean_interval_ms must be >= 0, got {mean_interval_ms}")
    rng = np.random.default_rng(seed)
    intervals = rng.exponential(mean_interval_ms, size=num_requests)
    return np.concatenate([[0.0], np.cumsum(intervals)[:-1]]).astype(float).tolist()


def burst_workload(
    *,
    num_requests: int,
    prompt_len_range: tuple[int, int] = (64, 256),
    output_len: int = 32,
    burst_fraction: float = 0.7,
    trickle_interval_ms: float = 50.0,
    vocab_size: int = 32000,
    seed: int = 0,
) -> Workload:
    """Most requests arrive at t=0; the rest trickle in (queue drains and refills)."""
    base = uniform_workload(
        num_requests=num_requests,
        prompt_len_range=prompt_len_range,
        output_len_range=(output_len, output_len),
        vocab_size=vocab_size,
        seed=seed,
    )
    burst_count = int(num_requests * burst_fraction)
    requests = []
    for index, request in enumerate(base.requests):
        offset = 0.0 if index < burst_count else (index - burst_count + 1) * trickle_interval_ms
        requests.append(
            WorkloadRequest(
                prompt_token_ids=request.prompt_token_ids,
                arrival_ms=offset,
                max_new_tokens=request.max_new_tokens,
                label="burst" if index < burst_count else "trickle",
            )
        )
    return Workload(
        name="burst",
        requests=requests,
        seed=seed,
        metadata={"burst_fraction": burst_fraction, "trickle_interval_ms": trickle_interval_ms},
    )


def with_arrivals(workload: Workload, offsets_ms: list[float]) -> Workload:
    """Return a copy of ``workload`` with new arrival offsets (one per request)."""
    if len(offsets_ms) != len(workload.requests):
        raise ValueError(f"got {len(offsets_ms)} arrival offsets for {len(workload.requests)} requests")
    if any(offset < 0 for offset in offsets_ms):
        raise ValueError("arrival offsets must be non-negative")
    requests = [
        WorkloadRequest(
            prompt_token_ids=request.prompt_token_ids,
            arrival_ms=float(offset),
            max_new_tokens=request.max_new_tokens,
            label=request.label,
        )
        for request, offset in zip(workload.requests, offsets_ms, strict=True)
    ]
    return Workload(
        name=workload.name,
        requests=requests,
        seed=workload.seed,
        metadata={**workload.metadata, "arrival_pattern": "custom"},
    )


def staggered_workload(workload: Workload, interval_ms: float) -> Workload:
    """Requests arrive one every ``interval_ms`` (fixed interval)."""
    if interval_ms < 0:
        raise ValueError(f"interval_ms must be >= 0, got {interval_ms}")
    offsets = [index * interval_ms for index in range(len(workload.requests))]
    staggered = with_arrivals(workload, offsets)
    staggered.metadata["arrival_pattern"] = f"interval({interval_ms}ms)"
    return staggered


def poisson_workload(workload: Workload, mean_interval_ms: float, seed: int = 0) -> Workload:
    """Requests arrive according to a seeded Poisson process."""
    offsets = poisson_arrivals(
        num_requests=len(workload.requests), mean_interval_ms=mean_interval_ms, seed=seed
    )
    poisson = with_arrivals(workload, offsets)
    poisson.metadata["arrival_pattern"] = f"poisson(mean={mean_interval_ms}ms)"
    return poisson


def kv_cache_matrix(
    *,
    prompt_lens: tuple[int, ...] = (128, 512, 1024, 2048),
    output_lens: tuple[int, ...] = (32, 128, 256),
    batch_sizes: tuple[int, ...] = (1,),
    vocab_size: int = 32000,
    seed: int = 0,
) -> list[Workload]:
    """The week-2 KV-cache experiment matrix (fixed shapes, controlled)."""
    workloads = []
    for prompt_len in prompt_lens:
        for output_len in output_lens:
            for batch_size in batch_sizes:
                workload = fixed_workload(
                    num_requests=batch_size,
                    prompt_len=prompt_len,
                    output_len=output_len,
                    vocab_size=vocab_size,
                    seed=seed,
                )
                workload.name = f"kv-p{prompt_len}-o{output_len}-b{batch_size}"
                workloads.append(workload)
    return workloads


def scheduling_matrix(
    *,
    seed: int = 0,
    vocab_size: int = 32000,
) -> list[Workload]:
    """The week-4 scheduling matrix: 128/32, 2048/32, 128/512 and mixed lengths."""
    workloads = [
        fixed_workload(num_requests=8, prompt_len=128, output_len=32, vocab_size=vocab_size, seed=seed),
        fixed_workload(num_requests=4, prompt_len=2048, output_len=32, vocab_size=vocab_size, seed=seed),
        fixed_workload(num_requests=8, prompt_len=128, output_len=512, vocab_size=vocab_size, seed=seed),
        mixed_workload(
            num_requests=8,
            short=(32, 64),
            long=(512, 1024),
            output_len=32,
            vocab_size=vocab_size,
            seed=seed,
        ),
    ]
    names = ["short-in-short-out", "long-in-short-out", "short-in-long-out", "mixed"]
    for workload, name in zip(workloads, names, strict=True):
        workload.name = name
    return workloads
