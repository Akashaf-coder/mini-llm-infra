"""Parity: the KV cache must not change a single logit.

FP32 tolerance is the spec's ``rtol=1e-5, atol=1e-6``.  Every row of a full
forward is compared against the logits the cached pipeline produces for the same
position, so an off-by-one in slot mapping or a stale block shows up immediately.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache import build_kv_cache
from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig
from mini_llm_infra.engine import InferenceEngine
from mini_llm_infra.generation import cached_step_logits
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.request import GenerateRequest, SamplingParams

RTOL = 1e-5
ATOL = 1e-6


def _cache_config(backend: str) -> CacheConfig:
    if backend == "contiguous":
        return CacheConfig(
            block_size=4,
            num_blocks=8,
            dtype=torch.float32,
            backend="contiguous",
            device="cpu",
            max_num_seqs=1,
            max_seq_len=32,
        )
    return CacheConfig(block_size=4, num_blocks=8, dtype=torch.float32, backend="paged", device="cpu")


def _engine(model: CausalLMModel, model_config: ModelConfig) -> InferenceEngine:
    cache_config = CacheConfig(
        block_size=4,
        num_blocks=16,
        dtype=torch.float32,
        backend="paged",
        device="cpu",
        max_num_seqs=4,
        max_seq_len=16,
    )
    scheduler_config = SchedulerConfig(max_num_seqs=2, max_num_batched_tokens=64)
    return InferenceEngine.from_config(model_config, cache_config, scheduler_config, model=model)


@pytest.mark.parametrize("backend", ["contiguous", "paged"])
@pytest.mark.parametrize("prompt_len", [1, 5, 13])
def test_cached_logits_match_full_forward(
    tiny_model: CausalLMModel, tiny_config: ModelConfig, backend: str, prompt_len: int
) -> None:
    torch.manual_seed(prompt_len)
    tokens = torch.randint(1, tiny_config.vocab_size, (prompt_len + 4,)).tolist()
    cache = build_kv_cache(_cache_config(backend), tiny_config)
    rows = cached_step_logits(tiny_model, cache, tokens, prompt_len)
    assert len(rows) == len(tokens)

    reference = tiny_model.forward(torch.tensor([tokens]), torch.arange(len(tokens)).unsqueeze(0))[0]
    for position, row in enumerate(rows):
        assert torch.allclose(row, reference[position], rtol=RTOL, atol=ATOL), (
            f"{backend} cache diverges at position {position} (prompt_len={prompt_len})"
        )


def test_paged_and_contiguous_agree_with_each_other(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    tokens = [5, 9, 2, 7, 11, 3, 8, 1, 4, 6, 12]
    contiguous = build_kv_cache(_cache_config("contiguous"), tiny_config)
    paged = build_kv_cache(_cache_config("paged"), tiny_config)
    rows_contiguous = cached_step_logits(tiny_model, contiguous, tokens, 6)
    rows_paged = cached_step_logits(tiny_model, paged, tokens, 6)
    for left, right in zip(rows_contiguous, rows_paged, strict=True):
        assert torch.allclose(left, right, rtol=RTOL, atol=ATOL)


def test_mha_config_parity(mha_model: CausalLMModel, mha_config: ModelConfig) -> None:
    tokens = [3, 4, 5, 6, 7, 8, 9, 10]
    cache = build_kv_cache(_cache_config("paged"), mha_config)
    rows = cached_step_logits(mha_model, cache, tokens, 4)
    reference = mha_model.forward(torch.tensor([tokens]), torch.arange(len(tokens)).unsqueeze(0))[0]
    for position, row in enumerate(rows):
        assert torch.allclose(row, reference[position], rtol=RTOL, atol=ATOL)


def test_length_32_prompt_parity(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    """Longer contexts cross many block boundaries (block_size=4)."""
    torch.manual_seed(99)
    tokens = torch.randint(1, tiny_config.vocab_size, (32,)).tolist()
    cache = build_kv_cache(_cache_config("paged"), tiny_config)
    rows = cached_step_logits(tiny_model, cache, tokens, 32)
    reference = tiny_model.forward(torch.tensor([tokens]), torch.arange(32).unsqueeze(0))[0]
    assert torch.allclose(rows[-1], reference[-1], rtol=RTOL, atol=ATOL)


def test_fragmented_physical_blocks_do_not_change_output_tokens(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    """Deliberately scatter a request's blocks, then require identical tokens."""
    prompt = [4, 5, 6, 7, 8, 9, 10, 11]
    params = SamplingParams(max_new_tokens=3)

    clean = _engine(tiny_model, tiny_config)
    expected = clean.generate([GenerateRequest(prompt=prompt, sampling_params=params)])[0]

    fragmented = _engine(tiny_model, tiny_config)
    decoy = fragmented.allocator.allocate(8)  # blocks 0..7
    fragmented.allocator.free([decoy[1], decoy[3], decoy[5]])
    request_id = fragmented.add_request(prompt, params)
    fragmented.step()  # prefill admits the request and allocates its blocks
    block_table = fragmented.request(request_id).block_table
    assert block_table is not None
    assert block_table.physical_block_ids == [decoy[1], decoy[3]], "blocks should be scattered"

    outputs = []
    while fragmented.has_unfinished_requests():
        outputs.extend(fragmented.step())
    assert outputs[0].output_token_ids == expected.output_token_ids
