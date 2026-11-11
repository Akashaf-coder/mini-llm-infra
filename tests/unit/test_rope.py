"""RoPE: table construction, position offsets and the relative-position property."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.model.rope import build_rope_cache


def test_table_matches_manual_formula() -> None:
    head_dim, max_pos, theta = 8, 16, 10000.0
    rope = build_rope_cache(head_dim, max_pos, theta)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim))
    for position in (0, 1, 5, 15):
        freqs = torch.arange(0, head_dim, dtype=torch.float64) * 0.0 + position * torch.cat(
            [inv_freq, inv_freq]
        )
        assert torch.allclose(rope.cos[position], freqs.cos().float(), atol=1e-6)
        assert torch.allclose(rope.sin[position], freqs.sin().float(), atol=1e-6)


def test_position_zero_is_identity() -> None:
    rope = build_rope_cache(head_dim=8, max_position_embeddings=16)
    x = torch.randn(2, 3, 4, 8)
    positions = torch.zeros(2, 3, dtype=torch.long)
    assert torch.allclose(rope.apply(x, positions), x)


def test_relative_position_invariance() -> None:
    """<rope(q, p), rope(k, p + delta)> must not depend on p."""
    rope = build_rope_cache(head_dim=8, max_position_embeddings=64)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 1, 8)
    delta = 3
    dots = []
    for position in (0, 7, 31):
        q_rot = rope.apply(q, torch.tensor([[position]]))
        k_rot = rope.apply(k, torch.tensor([[position + delta]]))
        dots.append(torch.sum(q_rot * k_rot).item())
    assert dots[0] == pytest.approx(dots[1], abs=1e-5)
    assert dots[0] == pytest.approx(dots[2], abs=1e-4)


def test_batched_application_equals_single_token_application() -> None:
    """Prefill positions 0..n-1 must rotate identically to per-token decode positions."""
    rope = build_rope_cache(head_dim=8, max_position_embeddings=32)
    x = torch.randn(1, 5, 2, 8)
    batched = rope.apply(x, torch.arange(5).unsqueeze(0))
    for position in range(5):
        single = rope.apply(x[:, position : position + 1], torch.tensor([[position]]))
        assert torch.allclose(batched[:, position : position + 1], single, atol=1e-6)


def test_non_contiguous_positions_are_allowed() -> None:
    """Decode passes an absolute position, not a zero-based index."""
    rope = build_rope_cache(head_dim=8, max_position_embeddings=32)
    x = torch.randn(1, 1, 1, 8)
    at_seven = rope.apply(x, torch.tensor([[7]]))
    at_zero = rope.apply(x, torch.tensor([[0]]))
    assert not torch.allclose(at_seven, at_zero)


def test_out_of_range_position_raises() -> None:
    rope = build_rope_cache(head_dim=8, max_position_embeddings=4)
    with pytest.raises(IndexError, match="exceeds RoPE table size"):
        rope.apply(torch.randn(1, 1, 1, 8), torch.tensor([[4]]))


def test_shape_and_dtype_validation() -> None:
    rope = build_rope_cache(head_dim=8, max_position_embeddings=4)
    with pytest.raises(ValueError, match="head_dim mismatch"):
        rope.apply(torch.randn(1, 2, 1, 4), torch.zeros(1, 2, dtype=torch.long))
    with pytest.raises(ValueError, match="positions shape"):
        rope.apply(torch.randn(1, 2, 1, 8), torch.zeros(1, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="expects"):
        rope.apply(torch.randn(1, 2, 8), torch.zeros(1, 2, dtype=torch.long))


def test_dtype_is_preserved() -> None:
    rope = build_rope_cache(head_dim=8, max_position_embeddings=4)
    half = torch.randn(1, 2, 1, 8, dtype=torch.bfloat16)
    assert rope.apply(half, torch.zeros(1, 2, dtype=torch.long)).dtype is torch.bfloat16


def test_odd_head_dim_rejected() -> None:
    with pytest.raises(ValueError, match="even"):
        build_rope_cache(head_dim=7, max_position_embeddings=4)
