"""Attention mask construction.

Two masks exist because the backends consume different forms:

* :func:`additive_mask` returns ``[B, 1, q_len, kv_len]`` with ``0`` for allowed
  and ``finfo.min`` for masked positions (eager kernel, research-friendly).
* :func:`boolean_mask` returns the same shape with ``True`` = attend (SDPA).

Masking rules for row ``b``:

* key ``j`` is visible only if ``j < kv_lens[b]`` (slots that were never written
  by this request must never leak into its attention);
* causal: query position ``i`` may see keys ``j <= kv_lens[b] - q_lens[b] + i``;
* padded query rows (``i >= q_lens[b]``) may attend everything -- their outputs
  are discarded, and keeping the row non-empty avoids NaN from a fully masked
  softmax.

``None`` is returned when no mask is needed at all (uniform-length decode, or a
uniform-length prefill where causality is expressed by the kernel itself).
"""

from __future__ import annotations

import torch

_FLOAT_DTYPES = (torch.float32, torch.float16, torch.bfloat16, torch.float64)


def visible_mask(
    q_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int,
    kv_len: int,
    *,
    uniform: bool | None = None,
) -> torch.Tensor | None:
    """``[B, 1, q_len, kv_len]`` bool mask (``True`` = attend), or ``None``.

    Args:
        q_lens: ``[B]`` valid query tokens per request.
        kv_lens: ``[B]`` total cached length per request after this step.
        q_len: padded query width of the batch.
        kv_len: padded key width of the batch.
    """
    if q_lens.numel() == 0:
        raise ValueError("mask construction requires at least one request")
    if uniform is None:
        uniform = bool((q_lens == q_len).all()) and bool((kv_lens == kv_len).all())
    if uniform and q_len == 1:
        return None  # pure decode fast path: every row sees all written keys
    device = q_lens.device
    positions = torch.arange(q_len, device=device)
    key_positions = torch.arange(kv_len, device=device)
    limit = (kv_lens - q_lens)[:, None] + positions[None, :]  # [B, q_len]
    causal = key_positions[None, None, :] <= limit[:, :, None]
    in_kv = key_positions[None, None, :] < kv_lens[:, None, None]
    visible = causal & in_kv
    padded_query = positions[None, :] >= q_lens[:, None]
    visible = visible | padded_query[:, :, None]
    if not bool(visible[:, 0, 0].all()):
        raise AssertionError("query position 0 of every request must see at least one key")
    return visible.unsqueeze(1)


def additive_mask(
    q_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int,
    kv_len: int,
    dtype: torch.dtype,
    *,
    uniform: bool | None = None,
) -> torch.Tensor | None:
    """``[B, 1, q_len, kv_len]`` additive mask (0 = attend), or ``None``."""
    if dtype not in _FLOAT_DTYPES:
        raise TypeError(f"unsupported mask dtype {dtype}")
    visible = visible_mask(q_lens, kv_lens, q_len, kv_len, uniform=uniform)
    if visible is None:
        return None
    mask = torch.zeros(visible.shape, dtype=dtype, device=visible.device)
    return mask.masked_fill_(~visible, torch.finfo(dtype).min)


def boolean_mask(
    q_lens: torch.Tensor,
    kv_lens: torch.Tensor,
    q_len: int,
    kv_len: int,
    *,
    uniform: bool | None = None,
) -> torch.Tensor | None:
    """Alias with an explicit name for SDPA (bool masks mean ``True`` = attend)."""
    return visible_mask(q_lens, kv_lens, q_len, kv_len, uniform=uniform)


def causal_mask(q_len: int, kv_len: int, device: torch.device | None = None) -> torch.Tensor:
    """Lower-triangular boolean mask for single-sequence prefill, ``[q_len, kv_len]``."""
    positions = torch.arange(q_len, device=device)[:, None]
    key_positions = torch.arange(kv_len, device=device)[None, :]
    return key_positions <= positions + (kv_len - q_len)
