"""Apple Silicon (MPS) smoke tests.

MPS results are *not* CUDA results: they are recorded separately and never mixed
into the formal performance numbers.  These tests exist to catch device-plumbing
regressions (unsupported ops, dtype gaps) on the developer machine.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache import build_kv_cache
from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig
from mini_llm_infra.engine import InferenceEngine
from mini_llm_infra.generation import generate_greedy_no_cache, generate_greedy_with_cache
from mini_llm_infra.kernels import build_attention_backend
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.request import GenerateRequest, SamplingParams

pytestmark = [
    pytest.mark.mps,
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device required"),
]


def _config() -> ModelConfig:
    return ModelConfig(
        vocab_size=96,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=64,
    )


def test_forward_on_mps() -> None:
    config = _config()
    model = CausalLMModel(config, attention_backend="eager", device="mps")
    ids = torch.tensor([[1, 2, 3, 4]], device="mps")
    logits = model.forward(ids, torch.arange(4, device="mps").unsqueeze(0))
    assert logits.device.type == "mps"
    assert torch.isfinite(logits).all()


def test_sdpa_matches_eager_on_mps() -> None:
    torch.manual_seed(0)
    q = torch.randn(1, 4, 4, 8, device="mps")
    k = torch.randn(1, 2, 4, 8, device="mps")
    v = torch.randn(1, 2, 4, 8, device="mps")
    from mini_llm_infra.model.metadata import AttentionMetadata

    metadata = AttentionMetadata(
        phase="prefill",
        q_lens=torch.tensor([4], device="mps"),
        kv_lens=torch.tensor([4], device="mps"),
        slot_mapping=torch.arange(4, device="mps"),
        token_indices=torch.arange(4, device="mps"),
    )
    eager = build_attention_backend("eager").forward(q, k, v, metadata=metadata, scale=8**-0.5)
    sdpa = build_attention_backend("sdpa").forward(q, k, v, metadata=metadata, scale=8**-0.5)
    assert torch.allclose(eager, sdpa, rtol=1e-4, atol=1e-5)


def test_generation_paths_agree_on_mps() -> None:
    config = _config()
    model = CausalLMModel(config, attention_backend="eager", device="mps")
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    no_cache = generate_greedy_no_cache(model, prompt, 5)
    cache_config = CacheConfig(
        block_size=4,
        num_blocks=16,
        dtype=torch.float32,
        backend="paged",
        device="mps",
        max_num_seqs=2,
        max_seq_len=32,
    )
    cache = build_kv_cache(cache_config, config)
    cached = generate_greedy_with_cache(model, cache, prompt, 5)
    assert cached.token_ids == no_cache.token_ids


def test_engine_on_mps() -> None:
    config = _config()
    cache_config = CacheConfig(
        block_size=4,
        num_blocks=32,
        dtype=torch.float32,
        backend="paged",
        device="mps",
        max_num_seqs=4,
        max_seq_len=32,
    )
    scheduler_config = SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=128)
    engine = InferenceEngine.from_config(config, cache_config, scheduler_config, attention_backend="sdpa")
    outputs = engine.generate(
        [
            GenerateRequest(prompt=[1, 2, 3, 4], sampling_params=SamplingParams(max_new_tokens=4)),
            GenerateRequest(prompt=[5, 6, 7], sampling_params=SamplingParams(max_new_tokens=4)),
        ]
    )
    assert len(outputs) == 2
    assert all(len(out.output_token_ids) == 4 for out in outputs)
