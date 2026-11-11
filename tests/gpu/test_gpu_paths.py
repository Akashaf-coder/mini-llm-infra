"""CUDA-only paths: fp16 numerics, SDPA dispatch, Triton kernels, GPU engine.

Skipped automatically without a CUDA device; run on the cloud host with::

    uv run pytest -m gpu -q
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache import build_kv_cache
from mini_llm_infra.config import CacheConfig, SchedulerConfig
from mini_llm_infra.engine import InferenceEngine
from mini_llm_infra.generation import cached_step_logits
from mini_llm_infra.kernels import build_attention_backend
from mini_llm_infra.model.metadata import AttentionMetadata
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.request import GenerateRequest, SamplingParams

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
]

# fp16 tolerance is declared explicitly and must not be widened without analysis.
FP16_RTOL = 1e-3
FP16_ATOL = 1e-3


def _metadata(kv_lens: list[int]) -> AttentionMetadata:
    batch = len(kv_lens)
    return AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(batch, dtype=torch.long, device="cuda"),
        kv_lens=torch.tensor(kv_lens, dtype=torch.long, device="cuda"),
        slot_mapping=torch.zeros(batch, dtype=torch.long, device="cuda"),
        token_indices=torch.arange(batch, dtype=torch.long, device="cuda"),
    )


def _tiny_config():
    from mini_llm_infra.config import ModelConfig

    return ModelConfig(
        vocab_size=128,
        hidden_size=64,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        max_position_embeddings=128,
    )


def test_fp16_forward_is_finite_and_close_to_fp32() -> None:
    config = _tiny_config()
    fp32 = CausalLMModel(config, attention_backend="eager", device="cuda", dtype=torch.float32)
    fp16 = CausalLMModel(config, attention_backend="eager", device="cuda", dtype=torch.float16)
    fp16.load_state_dict({k: v.half() for k, v in fp32.state_dict().items()})
    ids = torch.randint(1, config.vocab_size, (2, 16), device="cuda")
    positions = torch.arange(16, device="cuda").unsqueeze(0).expand(2, 16)
    out32 = fp32.forward(ids, positions)
    out16 = fp16.forward(ids, positions)
    assert torch.isfinite(out16).all()
    assert torch.allclose(out16.float(), out32, rtol=FP16_RTOL * 10, atol=FP16_ATOL * 10)


def test_sdpa_matches_eager_on_gpu() -> None:
    torch.manual_seed(0)
    q = torch.randn(2, 8, 4, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 4, 4, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 4, 4, 64, device="cuda", dtype=torch.float16)
    metadata = AttentionMetadata(
        phase="prefill",
        q_lens=torch.full((2,), 4, dtype=torch.long, device="cuda"),
        kv_lens=torch.full((2,), 4, dtype=torch.long, device="cuda"),
        slot_mapping=torch.arange(8, dtype=torch.long, device="cuda"),
        token_indices=torch.arange(8, dtype=torch.long, device="cuda"),
    )
    eager = build_attention_backend("eager").forward(q, k, v, metadata=metadata, scale=64**-0.5)
    sdpa = build_attention_backend("sdpa").forward(q, k, v, metadata=metadata, scale=64**-0.5)
    assert torch.allclose(eager.float(), sdpa.float(), rtol=FP16_RTOL, atol=FP16_ATOL)


def test_triton_decode_matches_eager() -> None:
    try:
        backend = build_attention_backend("triton")
    except RuntimeError as exc:  # Triton missing on the image
        pytest.skip(f"triton unavailable: {exc}")
    torch.manual_seed(1)
    lengths = [1, 7, 33, 128]
    kv_len = max(lengths)
    q = torch.randn(4, 8, 1, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(4, 8, kv_len, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(4, 8, kv_len, 64, device="cuda", dtype=torch.float16)
    metadata = _metadata(lengths)
    eager = build_attention_backend("eager").forward(q, k, v, metadata=metadata, scale=64**-0.5)
    triton_out = backend.forward(q, k, v, metadata=metadata, scale=64**-0.5)
    assert torch.allclose(triton_out.float(), eager.float(), rtol=FP16_RTOL, atol=FP16_ATOL)


def test_triton_prefill_falls_back_and_is_counted() -> None:
    try:
        backend = build_attention_backend("triton")
    except RuntimeError as exc:
        pytest.skip(f"triton unavailable: {exc}")
    q = torch.randn(1, 4, 5, 16, device="cuda", dtype=torch.float16)
    k = torch.randn(1, 4, 5, 16, device="cuda", dtype=torch.float16)
    v = torch.randn(1, 4, 5, 16, device="cuda", dtype=torch.float16)
    metadata = AttentionMetadata(
        phase="prefill",
        q_lens=torch.tensor([5], dtype=torch.long, device="cuda"),
        kv_lens=torch.tensor([5], dtype=torch.long, device="cuda"),
        slot_mapping=torch.arange(5, dtype=torch.long, device="cuda"),
        token_indices=torch.arange(5, dtype=torch.long, device="cuda"),
    )
    out = backend.forward(q, k, v, metadata=metadata, scale=16**-0.5)
    expected = build_attention_backend("eager").forward(q, k, v, metadata=metadata, scale=16**-0.5)
    assert torch.allclose(out.float(), expected.float(), rtol=FP16_RTOL, atol=FP16_ATOL)
    assert backend.prefill_fallbacks == 1


def test_cached_parity_on_gpu() -> None:
    config = _tiny_config()
    model = CausalLMModel(config, attention_backend="eager", device="cuda", dtype=torch.float32)
    cache_config = CacheConfig(
        block_size=16, num_blocks=16, dtype=torch.float32, backend="paged", device="cuda"
    )
    cache = build_kv_cache(cache_config, config)
    tokens = list(range(1, 41))
    rows = cached_step_logits(model, cache, tokens, 32)
    reference = model.forward(
        torch.tensor([tokens], device="cuda"), torch.arange(len(tokens), device="cuda").unsqueeze(0)
    )[0]
    for position, row in enumerate(rows):
        assert torch.allclose(row, reference[position], rtol=1e-5, atol=1e-6)


def test_engine_runs_on_gpu() -> None:
    config = _tiny_config()
    cache_config = CacheConfig(
        block_size=16, num_blocks=32, dtype=torch.float16, backend="paged", device="cuda"
    )
    scheduler_config = SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=256)
    engine = InferenceEngine.from_config(
        config, cache_config, scheduler_config, dtype=torch.float16, attention_backend="sdpa"
    )
    outputs = engine.generate(
        [
            GenerateRequest(prompt=[1, 2, 3, 4], sampling_params=SamplingParams(max_new_tokens=8)),
            GenerateRequest(prompt=[5, 6, 7], sampling_params=SamplingParams(max_new_tokens=8)),
        ]
    )
    assert len(outputs) == 2
    assert all(len(out.output_token_ids) == 8 for out in outputs)
    assert torch.cuda.max_memory_allocated() > 0
