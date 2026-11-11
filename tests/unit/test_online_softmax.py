"""Online-softmax reference: block streaming must equal the eager reference.

This is the CPU half of the week-6 kernel verification.  It pins the algorithm
(block boundaries, rescaling, partial final block, ragged lengths) so that the
GPU test only has to confirm the Triton translation.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.kernels.eager_attention import EagerAttentionBackend
from mini_llm_infra.kernels.reference_online_softmax import online_softmax_attention
from mini_llm_infra.model.metadata import AttentionMetadata


def _metadata(kv_lens: list[int]) -> AttentionMetadata:
    batch = len(kv_lens)
    return AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(batch, dtype=torch.long),
        kv_lens=torch.tensor(kv_lens, dtype=torch.long),
        slot_mapping=torch.zeros(batch, dtype=torch.long),
        token_indices=torch.arange(batch, dtype=torch.long),
    )


@pytest.mark.parametrize("block_n", [1, 4, 16, 64])
def test_matches_eager_for_various_block_sizes(block_n: int) -> None:
    torch.manual_seed(block_n)
    kv_len = 37  # deliberately not a multiple of the block size
    q = torch.randn(1, 4, 1, 8)
    k = torch.randn(1, 4, kv_len, 8)
    v = torch.randn(1, 4, kv_len, 8)
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([kv_len]), scale=8**-0.5)
    actual = online_softmax_attention(q, k, v, block_n=block_n)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_variable_sequence_lengths() -> None:
    torch.manual_seed(0)
    lengths = [1, 5, 17]
    kv_len = max(lengths)
    q = torch.randn(3, 2, 1, 8)
    k = torch.randn(3, 2, kv_len, 8)
    v = torch.randn(3, 2, kv_len, 8)
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata(lengths), scale=8**-0.5)
    actual = online_softmax_attention(q, k, v, block_n=4, seq_lens=torch.tensor(lengths))
    for row, length in enumerate(lengths):
        assert torch.allclose(actual[row], expected[row], rtol=1e-5, atol=1e-6), (
            f"row {row} with length {length} diverges"
        )


def test_gqa_heads_share_kv() -> None:
    torch.manual_seed(1)
    q = torch.randn(1, 8, 1, 8)
    k = torch.randn(1, 2, 9, 8)
    v = torch.randn(1, 2, 9, 8)
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([9]), scale=8**-0.5)
    actual = online_softmax_attention(q, k, v, block_n=4)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_head_dim_not_power_of_two() -> None:
    torch.manual_seed(2)
    q = torch.randn(1, 2, 1, 12)
    k = torch.randn(1, 2, 10, 12)
    v = torch.randn(1, 2, 10, 12)
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([10]), scale=12**-0.5)
    actual = online_softmax_attention(q, k, v, block_n=3)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_rejects_prefill_shaped_queries() -> None:
    with pytest.raises(ValueError, match="q_len=1"):
        online_softmax_attention(torch.randn(1, 2, 3, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))


def test_rejects_bad_block_size() -> None:
    with pytest.raises(ValueError, match="block_n"):
        online_softmax_attention(
            torch.randn(1, 2, 1, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), block_n=0
        )


def test_large_magnitude_logits_are_stable() -> None:
    """Online rescaling must not overflow where a naive sum would."""
    q = torch.full((1, 1, 1, 4), 100.0)
    k = torch.full((1, 1, 6, 4), 100.0)
    v = torch.randn(1, 1, 6, 4)
    out = online_softmax_attention(q, k, v, block_n=2)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[0, 0, 0], v.mean(dim=2)[0, 0], atol=1e-5)
