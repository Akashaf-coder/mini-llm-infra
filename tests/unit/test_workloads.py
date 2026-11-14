"""Workload generators must be in-vocabulary, seeded and shape-accurate."""

from __future__ import annotations

import pytest
from benchmarks.workloads import (
    Workload,
    burst_workload,
    fixed_workload,
    kv_cache_matrix,
    mixed_workload,
    poisson_arrivals,
    scheduling_matrix,
    uniform_workload,
)

VOCAB = 97


def _check(workload: Workload, vocab_size: int = VOCAB) -> None:
    assert workload.requests, "workload must not be empty"
    for request in workload.requests:
        assert request.prompt_len > 0
        assert request.max_new_tokens > 0
        assert all(0 < token < vocab_size for token in request.prompt_token_ids), (
            f"token out of vocabulary in {workload.name}: {min(request.prompt_token_ids)}.."
            f"{max(request.prompt_token_ids)}"
        )
        assert request.arrival_ms >= 0


def test_every_generator_stays_in_vocabulary() -> None:
    _check(fixed_workload(num_requests=3, prompt_len=16, output_len=4, vocab_size=VOCAB))
    _check(
        uniform_workload(num_requests=3, prompt_len_range=(4, 20), output_len_range=(1, 5), vocab_size=VOCAB)
    )
    _check(mixed_workload(num_requests=4, short=(4, 8), long=(16, 24), vocab_size=VOCAB))
    _check(burst_workload(num_requests=4, prompt_len_range=(4, 16), vocab_size=VOCAB))


def test_scheduling_matrix_uses_requested_vocabulary() -> None:
    """Regression: the mixed workload once ignored vocab_size and produced 31910."""
    for workload in scheduling_matrix(vocab_size=VOCAB):
        _check(workload)


def test_kv_cache_matrix_uses_requested_vocabulary() -> None:
    for workload in kv_cache_matrix(prompt_lens=(8,), output_lens=(2,), vocab_size=VOCAB):
        _check(workload)


def test_seeded_generation_is_reproducible() -> None:
    first = fixed_workload(num_requests=2, prompt_len=8, output_len=2, seed=5, vocab_size=VOCAB)
    second = fixed_workload(num_requests=2, prompt_len=8, output_len=2, seed=5, vocab_size=VOCAB)
    assert [r.prompt_token_ids for r in first.requests] == [r.prompt_token_ids for r in second.requests]

    other = fixed_workload(num_requests=2, prompt_len=8, output_len=2, seed=6, vocab_size=VOCAB)
    assert [r.prompt_token_ids for r in first.requests] != [r.prompt_token_ids for r in other.requests]


def test_burst_arrivals_are_structured() -> None:
    workload = burst_workload(
        num_requests=6, prompt_len_range=(4, 8), burst_fraction=0.5, trickle_interval_ms=10, seed=1
    )
    arrivals = [request.arrival_ms for request in workload.requests]
    assert arrivals[0] == 0.0
    assert arrivals[3] > 0.0
    assert arrivals == sorted(arrivals)


def test_poisson_arrivals_are_monotonic() -> None:
    arrivals = poisson_arrivals(num_requests=10, mean_interval_ms=20.0, seed=3)
    assert arrivals[0] == 0.0
    assert arrivals == sorted(arrivals)
    with pytest.raises(ValueError, match="mean_interval_ms"):
        poisson_arrivals(num_requests=2, mean_interval_ms=-1)


def test_workload_description() -> None:
    workload = uniform_workload(
        num_requests=4, prompt_len_range=(8, 8), output_len_range=(2, 2), vocab_size=VOCAB
    )
    described = workload.describe()
    assert described["num_requests"] == 4
    assert described["prompt_len_min"] == 8
    assert described["prompt_len_max"] == 8
    assert described["total_output_tokens"] == 8


def test_invalid_vocab_rejected() -> None:
    with pytest.raises(ValueError, match="vocab_size"):
        fixed_workload(num_requests=1, prompt_len=4, output_len=1, vocab_size=2)
    with pytest.raises(ValueError, match="prompt length"):
        fixed_workload(num_requests=1, prompt_len=0, output_len=1, vocab_size=VOCAB)
