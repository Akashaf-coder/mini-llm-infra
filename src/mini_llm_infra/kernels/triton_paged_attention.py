"""Fused paged decode-attention kernel (reads blocks directly, no gather).

The dense Triton decode kernel in :mod:`triton_attention` takes already-gathered
``[batch, kv_heads, kv_len, head_dim]`` K/V tensors, which forces
:class:`~mini_llm_infra.cache.paged.PagedKVCache` to materialise a dense copy of
every request's KV history on every layer and every step.  This kernel instead
takes the block table and walks physical blocks in place:

    slot = block_table[b, block] * block_size + offset

Only one query row per request exists in decode, so one program per
``(batch, query_head)`` streams the request's blocks with online softmax.  GQA is
handled by indexing the KV head belonging to the query head (no ``repeat_kv``
copy).

Prefill still uses the dense path (falling back to eager via
``TritonAttentionBackend``); this kernel is decode-only, like the dense one.
"""

from __future__ import annotations

from typing import Any

import torch

from mini_llm_infra.kernels.eager_attention import EagerAttentionBackend
from mini_llm_infra.kernels.triton_attention import HAS_TRITON, TRITON_IMPORT_ERROR, TritonAttentionBackend
from mini_llm_infra.model.metadata import AttentionMetadata

try:  # pragma: no cover - requires a Triton/CUDA host
    import triton

    if HAS_TRITON:
        import triton.language as tl
except ImportError as exc:  # pragma: no cover - macOS path
    triton = None
    tl = None
    HAS_TRITON = False
    TRITON_IMPORT_ERROR = str(exc)


if HAS_TRITON:  # pragma: no cover - requires a GPU host

    @triton.jit
    def _paged_decode_attention_kernel(
        Q,
        K,
        V,
        Out,
        BlockTables,
        SeqLens,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_ks,
        stride_kh,
        stride_kd,
        stride_vs,
        stride_vh,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_od,
        stride_btb,
        stride_btk,
        num_heads: tl.constexpr,
        num_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        block_size: tl.constexpr,
        scale,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        batch_index = pid // num_heads
        head_index = pid % num_heads
        kv_head = head_index // (num_heads // num_kv_heads)

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim
        q = tl.load(
            Q + batch_index * stride_qb + head_index * stride_qh + offs_d * stride_qd,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)

        seq_len = tl.load(SeqLens + batch_index)
        num_blocks = (seq_len + block_size - 1) // block_size
        m_i = tl.full((), float("-inf"), tl.float32)
        l_i = tl.full((), 0.0, tl.float32)
        acc = tl.zeros((BLOCK_D,), tl.float32)

        for block_index in range(0, num_blocks):
            block_id = tl.load(BlockTables + batch_index * stride_btb + block_index * stride_btk)
            offs_n = tl.arange(0, BLOCK_N)
            block_start = block_index * block_size
            mask_n = (offs_n < block_size) & (block_start + offs_n < seq_len)
            slots = block_id * block_size + offs_n

            k = tl.load(
                K + slots[:, None] * stride_ks + kv_head * stride_kh + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1) * scale
            scores = tl.where(mask_n, scores, float("-inf"))

            block_max = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            probs = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(probs, axis=0)

            v = tl.load(
                V + slots[:, None] * stride_vs + kv_head * stride_vh + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None] & mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc * alpha + tl.sum(probs[:, None] * v, axis=0)
            m_i = m_new

        out = acc / l_i
        tl.store(
            Out + batch_index * stride_ob + head_index * stride_oh + offs_d * stride_od,
            out,
            mask=mask_d,
        )


class TritonPagedAttentionBackend:
    """Decode attention that reads a paged KV cache directly.

    Usage: select ``triton_paged`` as the attention backend with a paged cache.
    During decode, :class:`~mini_llm_infra.model.attention.Attention` calls
    :meth:`forward_paged`; prefill (or a non-paged cache) falls back to the dense
    Triton backend, which itself falls back to eager for ``q_len > 1``.
    """

    name = "triton_paged"
    supports_paged_cache = True

    def __init__(
        self,
        *,
        num_warps: int = 4,
        num_stages: int = 2,
        block_n: int = 128,
    ) -> None:
        if block_n <= 0:
            raise ValueError(f"block_n must be positive, got {block_n}")
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.block_n = block_n
        self.prefill_fallbacks = 0
        self._dense = TritonAttentionBackend(block_n=block_n, num_warps=num_warps, num_stages=num_stages)
        self._eager = EagerAttentionBackend()

    @staticmethod
    def available() -> bool:
        return HAS_TRITON and torch.cuda.is_available()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        """Dense fallback path (prefill / contiguous cache)."""
        if not HAS_TRITON:
            raise RuntimeError(
                f"triton_paged backend requested but Triton is not installed ({TRITON_IMPORT_ERROR})"
            )
        if q.device.type != "cuda":
            raise RuntimeError(f"triton_paged backend requires a CUDA device, got {q.device.type!r}")
        if q.shape[2] != 1:
            self.prefill_fallbacks += 1
            return self._eager.forward(q, k, v, metadata=metadata, scale=scale)
        return self._dense.forward(q, k, v, metadata=metadata, scale=scale)

    def forward_paged(
        self,
        q: torch.Tensor,
        cache: Any,
        *,
        metadata: AttentionMetadata,
        scale: float,
        layer_idx: int,
    ) -> torch.Tensor:
        """Fused paged decode: read K/V blocks in place, no dense gather."""
        if not HAS_TRITON:
            raise RuntimeError(
                f"triton_paged backend requested but Triton is not installed ({TRITON_IMPORT_ERROR})"
            )
        if q.device.type != "cuda":
            raise RuntimeError(f"triton_paged backend requires a CUDA device, got {q.device.type!r}")
        if q.shape[2] != 1:
            raise ValueError(f"forward_paged expects decode q_len=1, got {q.shape[2]}")
        if metadata.block_tables is None:
            raise ValueError("forward_paged requires metadata.block_tables")

        batch, num_heads, _, head_dim = q.shape
        storage = cache.storage
        if layer_idx < 0 or layer_idx >= storage.shape[0]:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {storage.shape[0]})")
        num_kv_heads = int(storage.shape[3])
        if num_heads % num_kv_heads:
            raise ValueError(f"num_heads {num_heads} must be divisible by num_kv_heads {num_kv_heads}")
        block_size = int(cache.block_size)
        q = q.contiguous()
        out = torch.empty_like(q)
        k_layer = storage[layer_idx, 0]
        v_layer = storage[layer_idx, 1]
        block_tables = metadata.block_tables
        if block_tables.device != q.device or block_tables.dtype != torch.long:
            block_tables = block_tables.to(device=q.device, dtype=torch.long)
        if not block_tables.is_contiguous():
            block_tables = block_tables.contiguous()
        seq_lens = metadata.kv_lens.to(torch.int32)
        if seq_lens.device != q.device:
            seq_lens = seq_lens.to(q.device)
        if not seq_lens.is_contiguous():
            seq_lens = seq_lens.contiguous()

        q_b, q_h, _, q_d = (q.stride(i) for i in range(4))
        k_s, k_h, k_d = k_layer.stride()
        v_s, v_h, v_d = v_layer.stride()
        o_b, o_h, _, o_d = (out.stride(i) for i in range(4))
        bt_b, bt_k = block_tables.stride()
        block_d = triton.next_power_of_2(head_dim)
        block_n = triton.next_power_of_2(block_size)

        _paged_decode_attention_kernel[(batch * num_heads,)](
            q,
            k_layer,
            v_layer,
            out,
            block_tables,
            seq_lens,
            q_b,
            q_h,
            q_d,
            k_s,
            k_h,
            k_d,
            v_s,
            v_h,
            v_d,
            o_b,
            o_h,
            o_d,
            bt_b,
            bt_k,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            block_size=block_size,
            scale=scale,
            BLOCK_D=block_d,
            BLOCK_N=block_n,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        return out

    def launch_config(self) -> dict[str, Any]:
        return {
            "kernel": "triton_paged_decode_online_softmax",
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "dense_block_n": self.block_n,
            "prefill_fallbacks": self.prefill_fallbacks,
        }
