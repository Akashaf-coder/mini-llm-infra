"""Signature-level simulation of the Triton decode kernel's addressing.

Triton does not run on macOS, so the kernel body cannot be executed here.  This test
re-implements the kernel's *index arithmetic* in PyTorch — the same strides, the same
`offs_n`/`mask_n`/`mask_d` expressions, the same block loop and the same online-softmax
update — and compares it with the eager reference.

What this catches:

* transposed strides (``stride_kt`` vs ``stride_kd``),
* off-by-one block boundaries and partial final blocks,
* missing ``mask_d`` when ``head_dim`` is not a power of two (``BLOCK_D`` padding),
* ignoring per-row ``seq_len`` in a ragged decode batch,
* forgetting to mask lanes beyond ``seq_len`` before the online max.

What it cannot catch: codegen, vectorisation, launch configuration, memory-coalescing
or numerics of the actual Triton compiler.  That requires a CUDA device and is covered
by ``tests/gpu/test_gpu_paths.py::test_triton_decode_matches_eager``.

The distinction is stated in ``docs/experiments/attention-backends.md``: this is a
logic check, not a hardware verification.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.kernels.eager_attention import EagerAttentionBackend
from mini_llm_infra.model.metadata import AttentionMetadata


def _masked_load(flat: torch.Tensor, offsets: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``tl.load(ptr + offsets, mask=mask)`` — masked lanes never touch memory.

    Triton does not perform the load for masked lanes; a plain PyTorch gather would
    raise on those addresses, so clamp first and apply the mask afterwards.
    """
    clamped = offsets.clamp(0, flat.numel() - 1)
    return torch.where(mask, flat[clamped], torch.zeros(()))


def simulate_kernel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    seq_lens: torch.Tensor,
    scale: float,
    block_n: int,
) -> torch.Tensor:
    """One program per ``(batch, head)``, exactly as ``_decode_attention_kernel`` does.

    Args:
        q: ``[batch, heads, 1, head_dim]``
        k, v: ``[batch, kv_heads, kv_len, head_dim]`` (heads must already be expanded)
        seq_lens: ``[batch]`` valid lengths
        scale: softmax scale
        block_n: KV block width (``BLOCK_N``)

    Returns:
        ``[batch, heads, 1, head_dim]``
    """
    batch, heads, _, head_dim = q.shape
    block_d = 1 << (head_dim - 1).bit_length()  # triton.next_power_of_2(head_dim)

    q_b, q_h, _, q_d = (q.stride(i) for i in range(4))
    k_b, k_h, k_t, k_d = (k.stride(i) for i in range(4))
    v_b, v_h, v_t, v_d = (v.stride(i) for i in range(4))

    q_flat = q.reshape(-1)
    k_flat = k.reshape(-1)
    v_flat = v.reshape(-1)
    out = torch.zeros((batch, heads, 1, head_dim), dtype=torch.float32)

    offs_d = torch.arange(block_d)
    mask_d = offs_d < head_dim
    for batch_index in range(batch):
        for head_index in range(heads):
            # q = tl.load(Q + b*stride_qb + h*stride_qh + offs_d*stride_qd, mask=mask_d)
            q_offsets = batch_index * q_b + head_index * q_h + offs_d * q_d
            q_row = _masked_load(q_flat, q_offsets, mask_d).float()

            seq_len = int(seq_lens[batch_index])
            m_i = torch.tensor(float("-inf"))
            l_i = torch.tensor(0.0)
            acc = torch.zeros(block_d)

            for start_n in range(0, seq_len, block_n):
                offs_n = start_n + torch.arange(block_n)
                mask_n = offs_n < seq_len
                # k = tl.load(K + b*k_b + h*k_h + offs_n[:,None]*k_t + offs_d[None,:]*k_d,
                #             mask=mask_n[:,None] & mask_d[None,:])
                k_offsets = (
                    batch_index * k_b + head_index * k_h + offs_n[:, None] * k_t + offs_d[None, :] * k_d
                )
                k_block = _masked_load(k_flat, k_offsets, mask_n[:, None] & mask_d[None, :]).float()
                scores = (k_block * q_row[None, :]).sum(dim=1) * scale
                scores = torch.where(mask_n, scores, torch.full((), float("-inf")))

                block_max = scores.max()
                m_new = torch.maximum(m_i, block_max)
                alpha = torch.exp(m_i - m_new)
                probs = torch.exp(scores - m_new)
                l_i = l_i * alpha + probs.sum()

                v_offsets = (
                    batch_index * v_b + head_index * v_h + offs_n[:, None] * v_t + offs_d[None, :] * v_d
                )
                v_block = _masked_load(v_flat, v_offsets, mask_n[:, None] & mask_d[None, :]).float()
                acc = acc * alpha + (probs[:, None] * v_block).sum(dim=0)
                m_i = m_new

            out[batch_index, head_index, 0] = (acc / l_i)[:head_dim]
    return out


def _metadata(kv_lens: list[int]) -> AttentionMetadata:
    batch = len(kv_lens)
    return AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(batch, dtype=torch.long),
        kv_lens=torch.tensor(kv_lens, dtype=torch.long),
        slot_mapping=torch.zeros(batch, dtype=torch.long),
        token_indices=torch.arange(batch, dtype=torch.long),
    )


def _inputs(
    *, batch: int, heads: int, head_dim: int, kv_len: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(batch, heads, 1, head_dim, generator=generator)
    k = torch.randn(batch, heads, kv_len, head_dim, generator=generator)
    v = torch.randn(batch, heads, kv_len, head_dim, generator=generator)
    return q, k, v


@pytest.mark.parametrize("head_dim", [16, 64, 128])
@pytest.mark.parametrize("block_n", [16, 128])
def test_uniform_lengths_match_eager(head_dim: int, block_n: int) -> None:
    q, k, v = _inputs(batch=2, heads=2, head_dim=head_dim, kv_len=64, seed=1)
    scale = head_dim**-0.5
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([64, 64]), scale=scale)
    actual = simulate_kernel(q, k, v, seq_lens=torch.tensor([64, 64]), scale=scale, block_n=block_n)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_ragged_lengths_ignore_unwritten_lanes() -> None:
    """A ragged batch must mask lanes beyond each row's seq_len."""
    lengths = [1, 7, 33, 64]
    q, k, v = _inputs(batch=4, heads=2, head_dim=32, kv_len=max(lengths), seed=2)
    scale = 32**-0.5
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata(lengths), scale=scale)
    actual = simulate_kernel(q, k, v, seq_lens=torch.tensor(lengths), scale=scale, block_n=16)
    for row, length in enumerate(lengths):
        assert torch.allclose(actual[row], expected[row], rtol=1e-5, atol=1e-6), (
            f"row with seq_len={length} diverges"
        )


def test_partial_final_block_is_handled() -> None:
    """seq_len not a multiple of BLOCK_N: the tail block must be masked, not dropped."""
    q, k, v = _inputs(batch=1, heads=1, head_dim=16, kv_len=37, seed=3)
    scale = 16**-0.5
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([37]), scale=scale)
    for block_n in (8, 16, 32, 64):
        actual = simulate_kernel(q, k, v, seq_lens=torch.tensor([37]), scale=scale, block_n=block_n)
        assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6), (
            f"block_n={block_n} mishandles the partial tail"
        )


def test_head_dim_not_a_power_of_two_is_masked() -> None:
    """BLOCK_D pads to the next power of two; the padding lanes must be masked out."""
    q, k, v = _inputs(batch=1, heads=1, head_dim=48, kv_len=20, seed=4)
    scale = 48**-0.5
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([20]), scale=scale)
    actual = simulate_kernel(q, k, v, seq_lens=torch.tensor([20]), scale=scale, block_n=16)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_gqa_expanded_kv_heads() -> None:
    """The kernel is launched after repeat_kv, so every query head sees its own copy."""
    from mini_llm_infra.kernels.base import repeat_kv

    q, k, v = _inputs(batch=2, heads=8, head_dim=32, kv_len=32, seed=5)
    k = repeat_kv(k[:, :2], 4)
    v = repeat_kv(v[:, :2], 4)
    scale = 32**-0.5
    expected = EagerAttentionBackend().forward(q, k, v, metadata=_metadata([32, 32]), scale=scale)
    actual = simulate_kernel(q, k, v, seq_lens=torch.tensor([32, 32]), scale=scale, block_n=16)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_large_magnitude_is_numerically_stable() -> None:
    q = torch.full((1, 1, 1, 8), 50.0)
    k = torch.full((1, 1, 12, 8), 50.0)
    v = torch.randn(1, 1, 12, 8, generator=torch.Generator().manual_seed(6))
    out = simulate_kernel(q, k, v, seq_lens=torch.tensor([12]), scale=8**-0.5, block_n=4)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[0, 0, 0], v[0, 0].mean(dim=0), atol=1e-4)
