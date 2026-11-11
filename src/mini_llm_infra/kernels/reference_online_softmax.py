"""Torch reference for the block-streaming (online softmax) attention algorithm.

The Triton decode kernel in :mod:`mini_llm_infra.kernels.triton_attention` walks
the KV cache in blocks and keeps a running maximum/sum so that the full
``[q_len, kv_len]`` score matrix is never materialised.  The same traversal is
implemented here in plain PyTorch.

Why this file exists: Triton has no macOS build, so the GPU kernel cannot be
executed on a Mac.  This reference lets the *algorithm* be verified on CPU
(block boundaries, online rescaling, partial final block, variable lengths) and
serves as the numerical oracle for the CUDA test suite:

    pytest -m gpu tests/gpu/test_triton_kernels.py

If the kernel disagrees with this reference on GPU, the bug is in the kernel or
its indexing -- not in the algorithm.
"""

from __future__ import annotations

import torch

from mini_llm_infra.kernels.base import repeat_kv


def online_softmax_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    block_n: int = 16,
    scale: float | None = None,
    seq_lens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Streaming softmax attention for decode-shaped queries.

    Args:
        q: ``[batch, num_heads, q_len, head_dim]``.
        k: ``[batch, num_kv_heads, kv_len, head_dim]``.
        v: same as ``k``.
        block_n: KV block width (mirrors the Triton ``BLOCK_N``).
        scale: softmax scale, default ``head_dim ** -0.5``.
        seq_lens: ``[batch]`` valid lengths; keys beyond are ignored.

    Returns:
        ``[batch, num_heads, q_len, head_dim]``.

    Runs in float32 regardless of input dtype, like a real kernel accumulator.
    """
    if q.shape[2] != 1:
        raise ValueError(f"online_softmax_attention expects q_len=1, got {q.shape[2]}")
    if block_n <= 0:
        raise ValueError(f"block_n must be positive, got {block_n}")
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    num_groups = q.shape[1] // k.shape[1]
    k = repeat_kv(k, num_groups).float()
    v = repeat_kv(v, num_groups).float()
    batch, num_heads, _, head_dim = q.shape
    kv_len = k.shape[2]
    if seq_lens is None:
        seq_lens = torch.full((batch,), kv_len, dtype=torch.long, device=q.device)

    out = torch.zeros((batch, num_heads, head_dim), dtype=torch.float32, device=q.device)
    for row in range(batch):
        length = int(seq_lens[row])
        q_row = q[row, :, 0].float()  # [H, D]
        running_max = torch.full((num_heads,), float("-inf"))
        running_sum = torch.zeros(num_heads)
        accumulator = torch.zeros((num_heads, head_dim))
        for start in range(0, length, block_n):
            end = min(start + block_n, length)
            k_block = k[row, :, start:end]  # [H, n, D]
            scores = torch.einsum("hd,hnd->hn", q_row, k_block) * scale
            block_max = scores.max(dim=-1).values  # [H]
            new_max = torch.maximum(running_max, block_max)
            # Rescale the running accumulator when the block raises the max.
            alpha = torch.exp(running_max - new_max)
            probs = torch.exp(scores - new_max[:, None])
            running_sum = running_sum * alpha + probs.sum(dim=-1)
            v_block = v[row, :, start:end]
            accumulator = accumulator * alpha[:, None] + torch.einsum("hn,hnd->hd", probs, v_block)
            running_max = new_max
        out[row] = accumulator / running_sum[:, None]
    return out.unsqueeze(2)
