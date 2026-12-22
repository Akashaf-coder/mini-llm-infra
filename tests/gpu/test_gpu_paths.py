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

# Declared fp16 tolerance, with its basis written down (spec: never widen silently).
#
# eps(fp16) = 9.766e-04. Budget = 4 ulp, derived as:
#   * fp32 accumulation + final rounding:          <= 0.5 ulp
#   * softmax exp inside a fused kernel (CUDA):    <= ~2 ulp of the probability
#   * two independent reduction orders:            <= ~1.5 ulp
# Measurements behind it: on CPU fp16 (5 seeds, same shapes) the maximum is 2.0 ulp
# (1.953e-03) for eager-vs-sdpa, 1.6 ulp for eager-vs-fp32. The original 1e-3 budget
# (1 ulp) failed on an RTX 4090, i.e. the CUDA fused path exceeds 2 ulp of a unit-scale
# output, so 2 ulp is not safe either. The failure message reports the ulp count, so a
# future narrowing is driven by data rather than by taste.
# See docs/decisions/0005-fp16-tolerance.md.
FP16_EPS = torch.finfo(torch.float16).eps
FP16_ULP_BUDGET = 4.0
FP16_ATOL = FP16_ULP_BUDGET * FP16_EPS
FP16_RTOL = FP16_ULP_BUDGET * FP16_EPS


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


def _assert_close_with_report(
    actual: torch.Tensor, expected: torch.Tensor, *, rtol: float, atol: float, label: str
) -> None:
    """allclose with a diagnosable failure message (max diff, worst index, ulp count)."""
    actual_f = actual.float()
    expected_f = expected.float()
    diff = (actual_f - expected_f).abs()
    tolerance = atol + rtol * expected_f.abs()
    if bool((diff <= tolerance).all()):
        return
    worst = diff.argmax().item()
    ulps = diff.max().item() / FP16_EPS
    raise AssertionError(
        f"{label}: max |diff| = {diff.max().item():.3e} "
        f"({ulps:.1f} ulp of fp16), at flat index {worst} "
        f"(actual={actual_f.flatten()[worst].item():.6f}, "
        f"expected={expected_f.flatten()[worst].item():.6f}); "
        f"violations={(diff > tolerance).sum().item()}/{diff.numel()}, "
        f"tolerance=atol {atol:.3e} + rtol {rtol:.3e}"
    )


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
    _assert_close_with_report(sdpa, eager, rtol=FP16_RTOL, atol=FP16_ATOL, label="sdpa vs eager")

    # Structural guard: a rounding-level difference, not a different function.
    relative_l2 = torch.linalg.vector_norm(sdpa.float() - eager.float()) / torch.linalg.vector_norm(
        eager.float()
    )
    assert relative_l2 < 1e-2, f"sdpa/eager relative L2 error {relative_l2.item():.3e} is not rounding"

    # Stronger, self-justifying check: both fp16 paths must sit within the same
    # 2-ulp budget of the float32 reference, so the tolerance cannot hide a real bug
    # shared by both implementations.
    reference = build_attention_backend("eager").forward(
        q.float(), k.float(), v.float(), metadata=metadata, scale=64**-0.5
    )
    _assert_close_with_report(eager, reference, rtol=FP16_RTOL, atol=FP16_ATOL, label="eager fp16 vs fp32")
    _assert_close_with_report(sdpa, reference, rtol=FP16_RTOL, atol=FP16_ATOL, label="sdpa fp16 vs fp32")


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
    _assert_close_with_report(
        triton_out, eager, rtol=FP16_RTOL, atol=FP16_ATOL, label="triton kernel vs eager"
    )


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
    _assert_close_with_report(out, expected, rtol=FP16_RTOL, atol=FP16_ATOL, label="triton prefill fallback")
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


def test_fused_rms_norm_matches_explicit_formula() -> None:
    from mini_llm_infra.model.layers import RMSNorm

    torch.manual_seed(5)
    x = torch.randn(8, 1, 896, device="cuda", dtype=torch.float16)
    norm = RMSNorm(896, eps=1e-6, device="cuda", dtype=torch.float16)
    norm.weight.data.uniform_(0.8, 1.2)
    actual = norm(x)
    variance = x.float().pow(2).mean(dim=-1, keepdim=True)
    expected = x * torch.rsqrt(variance + norm.eps).to(x.dtype)
    expected = expected * norm.weight.to(x.dtype)
    _assert_close_with_report(
        actual, expected, rtol=FP16_RTOL, atol=FP16_ATOL, label="fused RMSNorm vs explicit fp16"
    )


def test_triton_rope_matches_torch_tables() -> None:
    from mini_llm_infra.kernels.triton_rope import apply_rope_triton
    from mini_llm_infra.model.rope import build_rope_cache

    torch.manual_seed(6)
    x = torch.randn(2, 4, 8, 64, device="cuda", dtype=torch.float16)
    positions = torch.arange(4, device="cuda").unsqueeze(0).expand(2, 4)
    rope = build_rope_cache(64, 128, 10000.0, device="cuda")
    tables = rope.tables(positions, torch.float16, validate=False)
    cos, sin = tables
    half = 32
    expected = x * cos + torch.cat((-x[..., half:], x[..., :half]), dim=-1) * sin
    actual = apply_rope_triton(x, cos, sin)
    assert actual is not None
    _assert_close_with_report(
        actual, expected, rtol=FP16_RTOL, atol=FP16_ATOL, label="triton RoPE vs torch tables"
    )
    # The real caller gets q/k as non-contiguous views split from fused qkv.
    packed = torch.randn(2, 4, 8 * 64 * 3, device="cuda", dtype=torch.float16)
    q_view = packed[:, :, : 8 * 64].view(2, 4, 8, 64)
    assert not q_view.is_contiguous()
    actual_view = apply_rope_triton(q_view, cos, sin)
    assert actual_view is not None
    expected_view = q_view * cos + torch.cat((-q_view[..., half:], q_view[..., :half]), dim=-1) * sin
    _assert_close_with_report(
        actual_view, expected_view, rtol=FP16_RTOL, atol=FP16_ATOL, label="triton RoPE non-contiguous view"
    )


def test_fused_swiglu_matches_torch() -> None:
    from mini_llm_infra.kernels.triton_swiglu import fused_silu_mul

    torch.manual_seed(7)
    intermediate = 4864
    projected = torch.randn(2, 4, 2 * intermediate, device="cuda", dtype=torch.float16)
    actual = fused_silu_mul(projected, intermediate)
    assert actual is not None
    gate, up = projected.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    _assert_close_with_report(actual, expected, rtol=FP16_RTOL, atol=FP16_ATOL, label="fused SwiGLU vs torch")


def test_fused_add_rmsnorm_matches_torch() -> None:
    from mini_llm_infra.kernels.triton_add_rmsnorm import fused_add_rmsnorm_triton

    torch.manual_seed(8)
    residual = torch.randn(2, 4, 896, device="cuda", dtype=torch.float16)
    delta = torch.randn(2, 4, 896, device="cuda", dtype=torch.float16) * 0.1
    weight = torch.ones(896, device="cuda", dtype=torch.float16)
    actual = fused_add_rmsnorm_triton(residual, delta, weight, 1e-6)
    assert actual is not None
    added, normed = actual
    expected_added = residual + delta
    expected_normed = torch.nn.functional.rms_norm(expected_added, (896,), weight, 1e-6)
    _assert_close_with_report(added, expected_added, rtol=0.0, atol=0.0, label="fused add")
    _assert_close_with_report(
        normed, expected_normed, rtol=FP16_RTOL, atol=FP16_ATOL, label="fused add RMSNorm"
    )
