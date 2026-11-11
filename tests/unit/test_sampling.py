"""Sampling: greedy, top-k, top-p, seeded reproducibility, parameter validation."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.request import SamplingParams
from mini_llm_infra.sampling import Sampler, apply_top_k, apply_top_p, greedy_tokens
from mini_llm_infra.utils.seed import make_generator


def test_greedy_picks_argmax() -> None:
    logits = torch.tensor([[0.1, 5.0, 0.2], [-1.0, -2.0, 3.0]])
    tokens = Sampler().sample(logits, [SamplingParams(max_new_tokens=1), SamplingParams(max_new_tokens=1)])
    assert tokens == [1, 2]
    assert greedy_tokens(logits) == [1, 2]


def test_top_k_keeps_only_k_candidates() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    filtered = apply_top_k(logits, 2)
    assert torch.isfinite(filtered).sum().item() == 2
    assert filtered[0, 3].item() == 4.0
    assert not torch.isfinite(filtered[0, 1])


def test_top_k_noop_when_k_covers_vocab() -> None:
    logits = torch.randn(1, 5)
    assert torch.equal(apply_top_k(logits, 5), logits)
    assert torch.equal(apply_top_k(logits, None), logits)


def test_top_p_keeps_nucleus() -> None:
    logits = torch.log(torch.tensor([[0.6, 0.3, 0.05, 0.05]]))
    filtered = apply_top_p(logits, 0.8)
    kept = torch.isfinite(filtered).sum().item()
    assert kept == 2  # 0.6 + 0.3 already exceeds 0.8


def test_top_p_always_keeps_top_token() -> None:
    logits = torch.log(torch.tensor([[0.99, 0.005, 0.005]]))
    filtered = apply_top_p(logits, 0.1)
    assert torch.isfinite(filtered[0, 0])


def test_seeded_sampling_is_reproducible() -> None:
    logits = torch.randn(1, 32, generator=torch.Generator().manual_seed(7))
    params = [SamplingParams(max_new_tokens=4, temperature=1.0, top_k=8, seed=11)]
    first = [Sampler().sample(logits, params, [make_generator(11)])[0] for _ in range(8)]
    second = [Sampler().sample(logits, params, [make_generator(11)])[0] for _ in range(8)]
    assert first == second


def test_generator_state_advances_between_calls() -> None:
    logits = torch.randn(1, 64, generator=torch.Generator().manual_seed(3))
    params = [SamplingParams(max_new_tokens=4, temperature=1.0, seed=5)]
    generator = make_generator(5)
    draws = {Sampler().sample(logits, params, [generator])[0] for _ in range(20)}
    assert len(draws) > 1


def test_stochastic_sampling_requires_generator() -> None:
    logits = torch.randn(1, 8)
    with pytest.raises(ValueError, match="generator"):
        Sampler().sample(logits, [SamplingParams(max_new_tokens=2, temperature=1.0)])


def test_batch_size_mismatch_raises() -> None:
    logits = torch.randn(3, 8)
    with pytest.raises(ValueError, match="sampling params for batch 3"):
        Sampler().sample(logits, [SamplingParams(max_new_tokens=1)])
    with pytest.raises(ValueError, match="generators for batch 2"):
        Sampler().sample(
            torch.randn(2, 8),
            [SamplingParams(max_new_tokens=1)] * 2,
            [make_generator(0)],
        )


def test_logits_must_be_2d() -> None:
    with pytest.raises(ValueError, match="2D|\\[batch, vocab\\]"):
        Sampler().sample(torch.randn(2, 3, 4), [SamplingParams(max_new_tokens=1)])


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"max_new_tokens": 0}, "max_new_tokens"),
        ({"max_new_tokens": 1, "temperature": -1.0}, "temperature"),
        ({"max_new_tokens": 1, "top_k": 0}, "top_k"),
        ({"max_new_tokens": 1, "top_p": 0.0}, "top_p"),
        ({"max_new_tokens": 1, "top_p": 1.5}, "top_p"),
        ({"max_new_tokens": 1, "seed": -1}, "seed"),
    ],
)
def test_sampling_params_validation(kwargs: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SamplingParams(**kwargs)  # type: ignore[arg-type]


def test_sampling_params_defaults_are_greedy() -> None:
    params = SamplingParams(max_new_tokens=3)
    assert params.is_greedy
    assert params.to_dict()["temperature"] == 0.0


def test_extreme_temperature_does_not_produce_nan() -> None:
    logits = torch.tensor([[1e4, -1e4, 0.0]])
    params = [SamplingParams(max_new_tokens=1, temperature=1e-6)]
    assert Sampler().sample(logits, params, [make_generator(0)])[0] == 0
