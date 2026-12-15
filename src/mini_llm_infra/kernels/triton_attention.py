"""Triton decode-attention kernel (online softmax over the KV cache).

Shape of the work: one program per ``(batch, query_head)`` pair.  The program
streams the KV cache in ``BLOCK_N`` token blocks, maintaining

    m_i  running row max of scores
    l_i  running softmax denominator
    acc  running weighted sum of V

and rescaling previous partial results whenever a block raises the maximum.  This
is the same algorithm as :mod:`reference_online_softmax`, which is verified on
CPU; the Triton translation is verified by the GPU test suite.

Prefill (``q_len > 1``) is deliberately **not** implemented here: a tiled causal
kernel with per-row masking is exactly the FlashAttention exercise listed as an
optional challenge in the roadmap.  When the ``triton`` backend is selected for a
prefill batch, this class delegates to the eager backend and counts the fallback,
so a report can never claim "custom kernel" for prefill latency.
"""

from __future__ import annotations

from typing import Any

import torch

from mini_llm_infra.kernels.base import repeat_kv
from mini_llm_infra.kernels.eager_attention import EagerAttentionBackend
from mini_llm_infra.model.metadata import AttentionMetadata

try:  # Triton ships Linux wheels only; macOS must stay importable.
    import triton
    import triton.language as tl

    HAS_TRITON = True
    TRITON_IMPORT_ERROR: str | None = None
except ImportError as exc:  # pragma: no cover - exercised on macOS
    tl = None
    HAS_TRITON = False
    TRITON_IMPORT_ERROR = str(exc)


if HAS_TRITON:  # pragma: no cover - requires a GPU host

    @triton.jit
    def _decode_attention_kernel(
        Q,
        K,
        V,
        Out,
        SeqLens,
        stride_qb,
        stride_qh,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vt,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_od,
        num_heads: tl.constexpr,
        head_dim: tl.constexpr,
        scale,
        BLOCK_D: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        batch_index = pid // num_heads
        head_index = pid % num_heads

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < head_dim
        q = tl.load(
            Q + batch_index * stride_qb + head_index * stride_qh + offs_d * stride_qd,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)

        seq_len = tl.load(SeqLens + batch_index)

        m_i = tl.full((), float("-inf"), tl.float32)
        l_i = tl.full((), 0.0, tl.float32)
        acc = tl.zeros((BLOCK_D,), tl.float32)

        for start_n in range(0, seq_len, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < seq_len
            k = tl.load(
                K
                + batch_index * stride_kb
                + head_index * stride_kh
                + offs_n[:, None] * stride_kt
                + offs_d[None, :] * stride_kd,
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
                V
                + batch_index * stride_vb
                + head_index * stride_vh
                + offs_n[:, None] * stride_vt
                + offs_d[None, :] * stride_vd,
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


class TritonAttentionBackend:
    """Decode-phase attention backed by a Triton kernel.

    Args:
        block_n: KV block width; 64/128 are reasonable for head_dim 64/128.
        num_warps: launch configuration, exposed for the tuning experiment.
        num_stages: software pipelining depth.

    Falls back to eager for prefill (see module docstring); ``prefill_fallbacks``
    counts how often that happened so reports stay honest.
    """

    name = "triton"
    supports_paged_cache = False

    def __init__(self, *, block_n: int = 128, num_warps: int = 4, num_stages: int = 2) -> None:
        if block_n <= 0:
            raise ValueError(f"block_n must be positive, got {block_n}")
        self.block_n = block_n
        self.num_warps = num_warps
        self.num_stages = num_stages
        self.prefill_fallbacks = 0
        self._eager = EagerAttentionBackend()

    @staticmethod
    def available() -> bool:
        """True when Triton is importable *and* a CUDA device is present."""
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
        if not HAS_TRITON:
            raise RuntimeError(
                "triton backend requested but Triton is not installed "
                f"({TRITON_IMPORT_ERROR}); install the 'cuda' extra on a Linux GPU host"
            )
        if q.device.type != "cuda":
            raise RuntimeError(
                f"triton backend requires a CUDA device, got {q.device.type!r}; "
                "use 'eager' or 'sdpa' on CPU/MPS"
            )
        if q.shape[2] != 1:
            # Prefill: no tiled causal kernel in version 1 (see module docstring).
            self.prefill_fallbacks += 1
            return self._eager.forward(q, k, v, metadata=metadata, scale=scale)

        num_groups = q.shape[1] // k.shape[1]
        k = repeat_kv(k, num_groups).contiguous()
        v = repeat_kv(v, num_groups).contiguous()
        batch, num_heads, _, head_dim = q.shape
        q = q.contiguous()
        out = torch.empty_like(q)
        block_d = triton.next_power_of_2(head_dim)

        def strides(tensor: torch.Tensor, dims: int) -> tuple[int, ...]:
            return tuple(tensor.stride(i) for i in range(dims))

        q_b, q_h, _, q_d = strides(q, 4)
        k_b, k_h, k_t, k_d = strides(k, 4)
        v_b, v_h, v_t, v_d = strides(v, 4)
        o_b, o_h, _, o_d = strides(out, 4)
        seq_lens = metadata.kv_lens.to(torch.int32).to(q.device, non_blocking=True)

        _decode_attention_kernel[(batch * num_heads,)](
            q,
            k,
            v,
            out,
            seq_lens,
            q_b,
            q_h,
            q_d,
            k_b,
            k_h,
            k_t,
            k_d,
            v_b,
            v_h,
            v_t,
            v_d,
            o_b,
            o_h,
            o_d,
            num_heads=num_heads,
            head_dim=head_dim,
            scale=scale,
            BLOCK_D=block_d,
            BLOCK_N=self.block_n,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
        )
        return out

    def launch_config(self) -> dict[str, Any]:
        """Configuration recorded in benchmark results."""
        return {
            "kernel": "triton_decode_online_softmax",
            "block_n": self.block_n,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "prefill_fallbacks": self.prefill_fallbacks,
        }
