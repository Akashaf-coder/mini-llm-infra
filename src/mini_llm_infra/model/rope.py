"""Rotary position embeddings (RoPE), Llama/Qwen2 convention.

Two conventions exist in the wild and mixing them silently produces garbage:

* interleaved ("GPT-NeoX style"): rotate pairs ``(x[2i], x[2i+1])``;
* half-split ("Llama/Qwen2 style"): rotate ``(x[i], x[i + d/2])``.

This project uses **half-split**, exactly like Hugging Face's
``Qwen2RotaryEmbedding``/``LlamaRotaryEmbedding`` with ``interleaved=False``, so
adapter parity tests are meaningful.  The cache stores full-width ``cos``/``sin``
tables (``cat(freqs, freqs)``) to match HF bit-for-bit in float32.

Shapes::

    x:         [batch, seq, num_heads, head_dim]
    positions: [batch, seq] int64
    return:    [batch, seq, num_heads, head_dim], same dtype as x

Positions are arbitrary (not necessarily 0..seq-1) which is required for decode:
a decode step passes ``positions = kv_len - 1`` for each request.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class RoPECache:
    """Precomputed cos/sin tables.

    Attributes:
        cos: ``[max_position, head_dim]`` float32.
        sin: ``[max_position, head_dim]`` float32.
        head_dim: rotated head width (even).
        rope_theta: base frequency.
    """

    cos: torch.Tensor
    sin: torch.Tensor
    head_dim: int
    rope_theta: float

    @property
    def max_position(self) -> int:
        return int(self.cos.shape[0])

    def tables(
        self, positions: torch.Tensor, dtype: torch.dtype, *, validate: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather and reshape cos/sin once for all layers of a forward pass.

        The result has shape ``[B, S, 1, head_dim]`` and is broadcast over heads.
        Sharing these tables removes 2 * num_layers gathers and dtype casts from
        every decode step, and performs the position-range check once instead of
        per layer (important for non-graph CUDA paths where that check syncs).
        """
        if validate and positions.numel() and int(positions.max()) >= self.max_position:
            raise IndexError(f"position {int(positions.max())} exceeds RoPE table size {self.max_position}")
        cos = self.cos.index_select(0, positions.reshape(-1).to(torch.long)).to(dtype)
        sin = self.sin.index_select(0, positions.reshape(-1).to(torch.long)).to(dtype)
        shape = (*positions.shape, self.head_dim)
        return cos.reshape(*shape).unsqueeze(2), sin.reshape(*shape).unsqueeze(2)

    def apply_tables(self, x: torch.Tensor, tables: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Apply precomputed :meth:`tables` without another gather or host check."""
        cos, sin = tables
        if x.is_cuda:
            from mini_llm_infra.kernels.triton_rope import apply_rope_triton  # noqa: PLC0415

            fused = apply_rope_triton(x, cos, sin)
            if fused is not None:
                return fused
        half = self.head_dim // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin

    def apply(self, x: torch.Tensor, positions: torch.Tensor, *, validate: bool = True) -> torch.Tensor:
        """Rotate ``x`` at ``positions``.

        Args:
            x: ``[batch, seq, num_heads, head_dim]`` (any float dtype).
            positions: ``[batch, seq]`` int64, each in ``[0, max_position)``.
            validate: check the position range with a host sync; set ``False``
                only inside a CUDA graph capture/replay where sync is forbidden.

        Returns:
            Tensor with the same shape/dtype/device as ``x``.
        """
        if x.dim() != 4:
            raise ValueError(f"RoPE expects [batch, seq, heads, head_dim], got {tuple(x.shape)}")
        if x.shape[-1] != self.head_dim:
            raise ValueError(f"head_dim mismatch: x has {x.shape[-1]}, rope has {self.head_dim}")
        if positions.shape != x.shape[:2]:
            raise ValueError(f"positions shape {tuple(positions.shape)} must equal {tuple(x.shape[:2])}")
        if validate and positions.numel() and int(positions.max()) >= self.max_position:
            raise IndexError(f"position {int(positions.max())} exceeds RoPE table size {self.max_position}")
        cos = self.cos.index_select(0, positions.reshape(-1).to(torch.long)).to(x.dtype)
        sin = self.sin.index_select(0, positions.reshape(-1).to(torch.long)).to(x.dtype)
        cos = cos.reshape(*positions.shape, self.head_dim).unsqueeze(2)
        sin = sin.reshape(*positions.shape, self.head_dim).unsqueeze(2)
        half = self.head_dim // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
        return x * cos + rotated * sin


def build_rope_cache(
    head_dim: int,
    max_position_embeddings: int,
    rope_theta: float = 10000.0,
    device: torch.device | str = "cpu",
) -> RoPECache:
    """Build the cos/sin tables in float32 (cast at use site, like HF)."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    if max_position_embeddings <= 0:
        raise ValueError(f"max_position_embeddings must be positive, got {max_position_embeddings}")
    inv_freq = 1.0 / (
        float(rope_theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim)
    )
    positions = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
    freqs = torch.outer(positions, inv_freq)  # [max_pos, head_dim/2]
    emb = torch.cat((freqs, freqs), dim=-1)
    return RoPECache(
        cos=emb.cos(),
        sin=emb.sin(),
        head_dim=head_dim,
        rope_theta=rope_theta,
    )


def rope_cache_from_config(config: Any, device: torch.device | str = "cpu") -> RoPECache:
    """Build from any object exposing the three RoPE fields (ModelConfig, HF config)."""
    return build_rope_cache(
        head_dim=config.head_dim,
        max_position_embeddings=config.max_position_embeddings,
        rope_theta=float(getattr(config, "rope_theta", 10000.0)),
        device=device,
    )
