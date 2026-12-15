"""Attention kernels: shapes, causality, GQA, ragged batches, backend parity."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.kernels.base import repeat_kv
from mini_llm_infra.kernels.eager_attention import EagerAttentionBackend
from mini_llm_infra.kernels.mask import additive_mask, causal_mask, visible_mask
from mini_llm_infra.kernels.sdpa_attention import SDPAAttentionBackend
from mini_llm_infra.model.metadata import AttentionMetadata


def _metadata(
    q_lens: list[int], kv_lens: list[int], phase: str = "prefill", slots: int = 0
) -> AttentionMetadata:
    total = sum(q_lens)
    return AttentionMetadata(
        phase=phase,  # type: ignore[arg-type]
        q_lens=torch.tensor(q_lens, dtype=torch.long),
        kv_lens=torch.tensor(kv_lens, dtype=torch.long),
        slot_mapping=torch.zeros(slots or total, dtype=torch.long),
        token_indices=torch.arange(total, dtype=torch.long),
    )


def _manual_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    q_start: int = 0,
    q_end: int | None = None,
    kv_len: int | None = None,
) -> torch.Tensor:
    """Single-sequence causal reference for one batch row."""
    q_end = q.shape[2] if q_end is None else q_end
    kv_len = k.shape[2] if kv_len is None else kv_len
    qs = q[:, :, q_start:q_end]
    ks = k[:, :, :kv_len]
    vs = v[:, :, :kv_len]
    groups = q.shape[1] // k.shape[1]
    ks = repeat_kv(ks, groups)
    vs = repeat_kv(vs, groups)
    scores = qs @ ks.transpose(-1, -2) / (q.shape[-1] ** 0.5)
    mask = causal_mask(qs.shape[2], kv_len).to(scores.device)
    scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
    return torch.softmax(scores.float(), dim=-1).to(q.dtype) @ vs


def test_output_shape() -> None:
    q = torch.randn(2, 4, 5, 8)
    k = torch.randn(2, 2, 5, 8)
    v = torch.randn(2, 2, 5, 8)
    out = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([5, 5], [5, 5]), scale=8**-0.5)
    assert out.shape == (2, 4, 5, 8)


def test_matches_manual_reference() -> None:
    q = torch.randn(1, 4, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    out = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([4], [4]), scale=8**-0.5)
    assert torch.allclose(out, _manual_attention(q, k, v), atol=1e-6)


def test_future_tokens_do_not_affect_past_positions() -> None:
    q = torch.randn(1, 4, 4, 8)
    k = torch.randn(1, 2, 4, 8)
    v = torch.randn(1, 2, 4, 8)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 3] += 5.0
    v2[:, :, 3] -= 5.0
    meta = _metadata([4], [4])
    out = EagerAttentionBackend().forward(q, k, v, metadata=meta, scale=8**-0.5)
    out2 = EagerAttentionBackend().forward(q, k2, v2, metadata=meta, scale=8**-0.5)
    assert torch.allclose(out[:, :, :3], out2[:, :, :3], atol=1e-6)
    assert not torch.allclose(out[:, :, 3], out2[:, :, 3])


def test_gqa_matches_repeated_kv() -> None:
    q = torch.randn(1, 8, 3, 8)
    k = torch.randn(1, 2, 3, 8)
    v = torch.randn(1, 2, 3, 8)
    out = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([3], [3]), scale=8**-0.5)
    reference = _manual_attention(q, k, v)
    assert torch.allclose(out, reference, atol=1e-6)


def test_decode_step_attends_whole_cached_context() -> None:
    q = torch.randn(1, 4, 1, 8)
    k = torch.randn(1, 2, 6, 8)
    v = torch.randn(1, 2, 6, 8)
    meta = _metadata([1], [6], phase="decode", slots=1)
    assert visible_mask(meta.q_lens, meta.kv_lens, 1, 6) is None
    out = EagerAttentionBackend().forward(q, k, v, metadata=meta, scale=8**-0.5)
    reference = _manual_attention(q, k, v, q_start=0, q_end=1, kv_len=6)
    assert torch.allclose(out, reference, atol=1e-6)


def test_ragged_batch_rows_are_independent() -> None:
    """Rows with shorter prompts must not see the padding of longer rows."""
    torch.manual_seed(0)
    q = torch.randn(2, 4, 5, 8)
    k = torch.randn(2, 2, 5, 8)
    v = torch.randn(2, 2, 5, 8)
    meta = _metadata([3, 5], [3, 5])
    out = EagerAttentionBackend().forward(q, k, v, metadata=meta, scale=8**-0.5)
    row0 = _manual_attention(q[:1], k[:1], v[:1], q_end=3, kv_len=3)
    row1 = _manual_attention(q[1:], k[1:], v[1:], q_end=5, kv_len=5)
    assert torch.allclose(out[0:1, :, :3], row0, atol=1e-6)
    assert torch.allclose(out[1:2], row1, atol=1e-6)


def test_ragged_shorter_row_ignores_foreign_values() -> None:
    """Change row 0's keys beyond its length; its own output must not move."""
    q = torch.randn(2, 4, 4, 8)
    k = torch.randn(2, 2, 4, 8)
    v = torch.randn(2, 2, 4, 8)
    meta = _metadata([2, 4], [2, 4])
    before = EagerAttentionBackend().forward(q, k, v, metadata=meta, scale=8**-0.5)
    k2, v2 = k.clone(), v.clone()
    k2[0, :, 2:] += 100.0
    v2[0, :, 2:] += 100.0
    after = EagerAttentionBackend().forward(q, k2, v2, metadata=meta, scale=8**-0.5)
    assert torch.allclose(before[0, :, :2], after[0, :, :2], atol=1e-6)


@pytest.mark.parametrize(
    ("q_len", "kv_len", "q_lens", "kv_lens"),
    [([4], [4], [4], [4]), ([1], [7], [1], [7]), ([4], [5], [3], [3])],
)
def test_sdpa_matches_eager(q_len: int, kv_len: int, q_lens: list[int], kv_lens: list[int]) -> None:
    q = torch.randn(1, 4, q_len[0], 8)
    k = torch.randn(1, 2, kv_len[0], 8)
    v = torch.randn(1, 2, kv_len[0], 8)
    ragged = q_lens[0] != q_len[0]
    meta = _metadata(q_lens, kv_lens, phase="decode" if q_len[0] == 1 else "prefill")
    eager_out = EagerAttentionBackend().forward(q, k, v, metadata=meta, scale=8**-0.5)
    sdpa_out = SDPAAttentionBackend().forward(q, k, v, metadata=meta, scale=8**-0.5)
    if ragged:
        # Only the valid query rows are well defined for both backends.
        eager_out = eager_out[:, :, : q_lens[0]]
        sdpa_out = sdpa_out[:, :, : q_lens[0]]
    assert torch.allclose(eager_out, sdpa_out, rtol=1e-5, atol=1e-6)


# fp16 parity is checked on CPU as well, so the backend tolerance is exercised by the
# default suite instead of only on a GPU host. Budget and derivation:
# docs/decisions/0005-fp16-tolerance.md (4 ulp; CPU observes 2 ulp).
FP16_EPS = torch.finfo(torch.float16).eps
FP16_ULP_BUDGET = 4.0
FP16_ATOL = FP16_ULP_BUDGET * FP16_EPS
FP16_RTOL = FP16_ULP_BUDGET * FP16_EPS


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_sdpa_matches_eager_in_float16(seed: int) -> None:
    """Two fp16 reduction orders may differ by up to ~2 ulp; both must match fp32.

    Basis: docs/decisions/0005-fp16-tolerance.md (measured max 2 ulp = 1.953e-03).
    """
    torch.manual_seed(seed)
    q = torch.randn(2, 8, 4, 64, dtype=torch.float16)
    k = torch.randn(2, 4, 4, 64, dtype=torch.float16)
    v = torch.randn(2, 4, 4, 64, dtype=torch.float16)
    meta = _metadata([4, 4], [4, 4])
    eager = EagerAttentionBackend().forward(q, k, v, metadata=meta, scale=64**-0.5)
    sdpa = SDPAAttentionBackend().forward(q, k, v, metadata=meta, scale=64**-0.5)
    reference = EagerAttentionBackend().forward(
        q.float(), k.float(), v.float(), metadata=meta, scale=64**-0.5
    )

    relative_l2 = torch.linalg.vector_norm(sdpa.float() - eager.float()) / torch.linalg.vector_norm(
        eager.float()
    )
    assert relative_l2 < 1e-2, f"sdpa/eager relative L2 error {relative_l2.item():.3e} is not rounding"

    pairs = (
        ("sdpa vs eager", sdpa, eager),
        ("eager fp16 vs fp32", eager, reference),
        ("sdpa fp16 vs fp32", sdpa, reference),
    )
    for label, actual, expected in pairs:
        diff = (actual.float() - expected.float()).abs()
        budget = FP16_ATOL + FP16_RTOL * expected.float().abs()
        assert bool((diff <= budget).all()), (
            f"{label}: max |diff| = {diff.max().item():.3e} "
            f"({diff.max().item() / FP16_EPS:.1f} ulp), "
            f"violations={(diff > budget).sum().item()}/{diff.numel()}"
        )


def test_additive_mask_uses_min_and_none_fast_path() -> None:
    q_lens = torch.tensor([1, 1])
    kv_lens = torch.tensor([5, 5])
    assert additive_mask(q_lens, kv_lens, 1, 5, torch.float32) is None
    mask = additive_mask(torch.tensor([3]), torch.tensor([3]), 3, 3, torch.float32)
    assert mask is not None and mask.shape == (1, 1, 3, 3)
    assert mask[0, 0, 0, 2] == torch.finfo(torch.float32).min
    assert mask[0, 0, 2, 0] == 0.0


def test_metadata_prepares_uniformity_and_caches_masks() -> None:
    meta = _metadata([3, 5], [3, 5])
    assert meta.prepare(5) == 5
    assert meta.prepared_kv_len() == 5
    assert meta.uniform_batch(5, 5) is False
    bool_mask = meta.boolean_mask(5, 5)
    assert bool_mask is meta.boolean_mask(5, 5)
    assert torch.equal(bool_mask, visible_mask(meta.q_lens, meta.kv_lens, 5, 5))
    additive = meta.additive_mask(5, 5, torch.float32)
    assert additive is meta.additive_mask(5, 5, torch.float32)
    assert torch.equal(additive, additive_mask(meta.q_lens, meta.kv_lens, 5, 5, torch.float32))


def test_metadata_decode_uniform_fast_path_has_no_mask() -> None:
    meta = _metadata([1, 1], [5, 5], phase="decode", slots=2)
    meta.prepare(1)
    assert meta.uniform_batch(1, 5) is True
    assert meta.boolean_mask(1, 5) is None
    assert meta.additive_mask(1, 5, torch.float32) is None


def test_metadata_validation() -> None:
    with pytest.raises(ValueError, match="phase"):
        AttentionMetadata(
            phase="both",  # type: ignore[arg-type]
            q_lens=torch.tensor([1]),
            kv_lens=torch.tensor([1]),
            slot_mapping=torch.zeros(1, dtype=torch.long),
            token_indices=torch.zeros(1, dtype=torch.long),
        )
    with pytest.raises(ValueError, match="kv_lens must be"):
        AttentionMetadata(
            phase="decode",
            q_lens=torch.tensor([2]),
            kv_lens=torch.tensor([1]),
            slot_mapping=torch.zeros(2, dtype=torch.long),
            token_indices=torch.zeros(2, dtype=torch.long),
        )
