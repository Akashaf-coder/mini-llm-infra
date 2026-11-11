"""Batch geometry description for one model forward.

One object is built per scheduling step by
:mod:`mini_llm_infra.runner.input_builder` and passed through every layer, so
that all layers agree on where each token's K/V slot lives.

Padding convention: ``input_ids`` is right-padded to ``q_len``.  Row ``b`` has
``q_lens[b]`` real tokens starting at position 0.  This wastes some prefill FLOPs
compared with vLLM's flattened packing, and the waste is reported explicitly in
the benchmark (``padding_waste``) instead of being hidden.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

Phase = Literal["prefill", "decode"]


@dataclass
class AttentionMetadata:
    """Where the tokens of a step are, both logically and physically.

    Attributes:
        phase: ``"prefill"`` or ``"decode"``.
        q_lens: ``[batch]`` number of *valid* query tokens per row.
        kv_lens: ``[batch]`` cached tokens after this step's write
            (``kv_len >= q_len``; for decode ``q_len == 1``).
        slot_mapping: ``[num_valid_tokens]`` flat physical slots for the K/V
            written this step, ordered by row then position.
        token_indices: ``[num_valid_tokens]`` indices into the flattened
            ``[batch * q_len]`` token order, used to select the compaction
            subset from padded tensors.
        block_tables: ``[batch, max_blocks]`` physical block ids per row, or
            ``None`` for the contiguous cache.
        logit_indices: ``[batch]`` index of the last valid token per row in the
            flattened ``[batch * q_len]`` token order.
    """

    phase: Phase
    q_lens: torch.Tensor
    kv_lens: torch.Tensor
    slot_mapping: torch.Tensor
    token_indices: torch.Tensor
    block_tables: torch.Tensor | None = None
    logit_indices: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.phase not in ("prefill", "decode"):
            raise ValueError(f"phase must be 'prefill' or 'decode', got {self.phase!r}")
        if self.q_lens.dim() != 1 or self.kv_lens.dim() != 1:
            raise ValueError("q_lens and kv_lens must be 1-D")
        if self.q_lens.numel() != self.kv_lens.numel():
            raise ValueError(
                f"q_lens has {self.q_lens.numel()} entries but kv_lens has {self.kv_lens.numel()}"
            )
        if torch.any(self.q_lens < 1):
            raise ValueError("every request must contribute at least one query token")
        if torch.any(self.kv_lens < self.q_lens):
            raise ValueError("kv_lens must be >= q_lens (context includes the new tokens)")
        if self.slot_mapping.dim() != 1 or self.token_indices.dim() != 1:
            raise ValueError("slot_mapping and token_indices must be 1-D")

    @property
    def batch_size(self) -> int:
        return int(self.q_lens.numel())

    @property
    def q_len(self) -> int:
        """Padding width (max query length in the batch)."""
        return int(self.q_lens.max())

    @property
    def kv_len(self) -> int:
        """Max cached length in the batch."""
        return int(self.kv_lens.max())

    @property
    def num_valid_tokens(self) -> int:
        """Sum of ``q_lens`` -- real work in this step."""
        return int(self.q_lens.sum())

    @property
    def num_padded_tokens(self) -> int:
        """Tokens processed but discarded (``batch * q_len - num_valid``)."""
        return self.batch_size * self.q_len - self.num_valid_tokens

    def is_decode(self) -> bool:
        return self.phase == "decode"

    def is_ragged(self) -> bool:
        """True when rows disagree on length, so a mask is unavoidable."""
        return self.q_len != int(self.q_lens.min()) or self.kv_len != int(self.kv_lens.min())

    def causal_offset(self) -> torch.Tensor:
        """``[batch]`` number of cached tokens that precede the first query."""
        return self.kv_lens - self.q_lens

    def __repr__(self) -> str:
        return (
            f"AttentionMetadata(phase={self.phase}, batch={self.batch_size}, "
            f"q_len={self.q_len}, kv_len={self.kv_len}, "
            f"valid_tokens={self.num_valid_tokens}, padded={self.num_padded_tokens})"
        )


def default_metadata(
    batch_size: int,
    seq_len: int,
    with_cache: bool,
    device: torch.device | str = "cpu",
) -> AttentionMetadata:
    """Metadata for a plain, uniform forward pass (all tokens real).

    Used by tests and examples that call the model directly instead of going
    through the scheduler.  ``slot_mapping`` is empty when there is no cache.
    """
    device = torch.device(device)
    q_lens = torch.full((batch_size,), seq_len, dtype=torch.long, device=device)
    token_indices = torch.arange(batch_size * seq_len, dtype=torch.long, device=device)
    slot_mapping = torch.empty(0, dtype=torch.long, device=device) if not with_cache else token_indices
    return AttentionMetadata(
        phase="prefill",
        q_lens=q_lens,
        kv_lens=q_lens.clone(),
        slot_mapping=slot_mapping,
        token_indices=token_indices,
        block_tables=None,
        logit_indices=torch.arange(batch_size, device=device) * seq_len + (seq_len - 1),
    )
