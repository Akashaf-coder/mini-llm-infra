"""CPU reference for paged decode attention.

This mirrors the block-table addressing of the Triton paged decode kernel without
materialising a dense ``[B, H, T, D]`` KV tensor: for each request it walks the
physical blocks named by the block table, reads only the tokens that belong to the
request, and runs the same online-softmax update as the kernel.

It is used by unit tests on CPU (where Triton cannot run) and as a numerical oracle
for the GPU test suite.  The implementation is intentionally explicit and slow.
"""

from __future__ import annotations

import torch

from mini_llm_infra.cache.paged import PagedKVCache
from mini_llm_infra.model.metadata import AttentionMetadata


def paged_decode_reference(
    q: torch.Tensor,
    cache: PagedKVCache,
    metadata: AttentionMetadata,
    *,
    layer_idx: int = 0,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute decode attention directly from paged KV blocks.

    Args:
        q: ``[batch, num_heads, 1, head_dim]``.
        cache: a paged cache whose storage layout is
            ``[num_layers, 2, num_blocks * block_size, num_kv_heads, head_dim]``.
        metadata: provides ``block_tables [batch, max_blocks]`` and
            ``kv_lens [batch]``; ``kv_lens`` includes the token written this step.
        layer_idx: layer to read.
        scale: softmax scale, default ``head_dim ** -0.5``.

    Returns:
        ``[batch, num_heads, 1, head_dim]`` in ``q.dtype``.
    """
    if q.shape[2] != 1:
        raise ValueError(f"paged_decode_reference expects q_len=1, got {q.shape[2]}")
    if metadata.block_tables is None:
        raise ValueError("paged_decode_reference requires metadata.block_tables")
    if scale is None:
        scale = q.shape[-1] ** -0.5

    storage = cache.storage
    if layer_idx < 0 or layer_idx >= storage.shape[0]:
        raise IndexError(f"layer_idx {layer_idx} out of range [0, {storage.shape[0]})")
    batch, num_heads, _, head_dim = q.shape
    num_kv_heads = storage.shape[3]
    if num_heads % num_kv_heads:
        raise ValueError(f"num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}")
    groups = num_heads // num_kv_heads
    block_size = cache.block_size
    device = q.device
    out = torch.empty((batch, num_heads, 1, head_dim), dtype=torch.float32, device=device)
    block_tables = metadata.block_tables

    for row in range(batch):
        seq_len = int(metadata.kv_lens[row])
        if seq_len <= 0:
            raise ValueError(f"request row {row} has no cached tokens")
        num_blocks = (seq_len + block_size - 1) // block_size
        m_i = torch.full((num_heads,), float("-inf"), device=device)
        l_i = torch.zeros((num_heads,), device=device)
        acc = torch.zeros((num_heads, head_dim), device=device)
        q_row = q[row, :, 0].to(torch.float32)  # [Hq, D]

        for block_index in range(num_blocks):
            block_id = int(block_tables[row, block_index])
            logical_start = block_index * block_size
            block_len = min(block_size, seq_len - logical_start)
            offsets = torch.arange(block_len, device=device)
            slots = block_id * block_size + offsets
            k_block = storage[layer_idx, 0].index_select(0, slots)  # [block_len, Hkv, D]
            v_block = storage[layer_idx, 1].index_select(0, slots)
            kv_indices = torch.arange(num_heads, device=device) // groups
            k_block = k_block.index_select(1, kv_indices).to(torch.float32)  # [block_len, Hq, D]
            v_block = v_block.index_select(1, kv_indices).to(torch.float32)
            scores = torch.einsum("hd,thd->ht", q_row, k_block) * scale  # [Hq, block_len]
            block_max = scores.max(dim=-1).values
            m_new = torch.maximum(m_i, block_max)
            alpha = torch.exp(m_i - m_new)
            probs = torch.exp(scores - m_new[:, None])
            l_i = l_i * alpha + probs.sum(dim=-1)
            acc = acc * alpha[:, None] + torch.einsum("ht,thd->hd", probs, v_block)
            m_i = m_new

        out[row, :, 0] = acc / l_i[:, None]
    return out.to(dtype=q.dtype, device=device)
