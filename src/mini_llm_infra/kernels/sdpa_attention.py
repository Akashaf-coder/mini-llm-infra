"""PyTorch SDPA attention backend.

``torch.nn.functional.scaled_dot_product_attention`` dispatches to a fused
kernel (flash / mem-efficient / math) depending on dtype, device and shape.  We
record which backend it would pick for the Mac and CUDA paths in the benchmark
report, because "SDPA" is a dispatcher, not a single kernel.

Mask policy:

* uniform decode (``q_len == 1``, all rows full): no mask at all, ``is_causal=False``;
* single-sequence uniform prefill (``q_len == kv_len`` and all rows full):
  ``is_causal=True`` -- let the fused kernel apply the triangle itself;
* ragged batches (mixed prompt lengths): explicit boolean mask.

The three paths are tested to agree with the eager reference.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from mini_llm_infra.kernels.base import repeat_kv
from mini_llm_infra.kernels.mask import boolean_mask
from mini_llm_infra.model.metadata import AttentionMetadata


class SDPAAttentionBackend:
    """Fused scaled dot-product attention via ``torch.nn.functional``."""

    name = "sdpa"

    def __init__(self, *, enable_gqa_repeat: bool = True) -> None:
        # PyTorch >= 2.5 supports native GQA in SDPA; repeating KV heads is the
        # portable path and keeps parity across torch versions.
        self.enable_gqa_repeat = enable_gqa_repeat

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        metadata: AttentionMetadata,
        scale: float,
    ) -> torch.Tensor:
        q_len = q.shape[2]
        kv_len = k.shape[2]
        uniform = bool((metadata.q_lens == q_len).all()) and bool((metadata.kv_lens == kv_len).all())

        if self.enable_gqa_repeat:
            num_groups = q.shape[1] // k.shape[1]
            k = repeat_kv(k, num_groups)
            v = repeat_kv(v, num_groups)
            enable_gqa = False
        else:
            enable_gqa = q.shape[1] != k.shape[1]

        if uniform and q_len == 1:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=False, scale=scale)
        elif uniform and q_len == kv_len:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, is_causal=True, scale=scale, enable_gqa=enable_gqa
            )
        else:
            mask = boolean_mask(metadata.q_lens, metadata.kv_lens, q_len, kv_len)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, is_causal=False, scale=scale, enable_gqa=enable_gqa
            )
        return out


def sdpa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    metadata: AttentionMetadata,
    scale: float | None = None,
) -> torch.Tensor:
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return SDPAAttentionBackend().forward(q, k, v, metadata=metadata, scale=scale)


def active_sdpa_backend(device: torch.device | str, dtype: torch.dtype) -> dict[str, Any]:
    """Report which SDPA sub-kernels are usable on this device.

    ``torch.backends.cuda.sdp_kernel`` only applies to CUDA; for CPU/MPS we report
    the availability flags so the experiment write-up can state the truth.
    """
    device = torch.device(device)
    info: dict[str, Any] = {
        "device": device.type,
        "dtype": str(dtype).replace("torch.", ""),
        "torch_version": torch.__version__,
    }
    if device.type == "cuda":
        info.update(
            {
                "cuda_flash_available": torch.backends.cuda.flash_sdp_enabled(),
                "cuda_mem_efficient_available": torch.backends.cuda.mem_efficient_sdp_enabled(),
                "cuda_math_available": torch.backends.cuda.math_sdp_enabled(),
            }
        )
    else:
        info["note"] = "SDPA dispatches to the math or fused CPU/MPS kernel; no flash splitting"
    return info
