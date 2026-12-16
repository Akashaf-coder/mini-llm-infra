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

from dataclasses import dataclass, field
from typing import Any, Literal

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
        needs_token_select: whether ``token_indices`` must be used to compact padded
            query tokens before the cache write.  Inputs built for decode have no
            padding, so the builder sets this ``False`` and ``Attention`` skips an
            ``index_select`` per layer.
    """

    phase: Phase
    q_lens: torch.Tensor
    kv_lens: torch.Tensor
    slot_mapping: torch.Tensor
    token_indices: torch.Tensor
    block_tables: torch.Tensor | None = None
    logit_indices: torch.Tensor | None = None
    needs_token_select: bool = True
    skip_validation: bool = False
    _prepared_for: tuple[int, int] | None = field(default=None, init=False, repr=False, compare=False)
    _prepared_uniform: bool = field(default=False, init=False, repr=False, compare=False)
    _boolean_masks: dict[tuple[int, int], torch.Tensor | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _additive_masks: dict[tuple[int, int, torch.dtype], torch.Tensor | None] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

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

    # -- per-step precomputation ------------------------------------------
    def prepare(self, q_len: int, cache: Any | None = None) -> int:
        """Resolve batch-uniformity and cache bounds *once* per forward pass.

        Everything the attention backends used to ask per layer (``q_lens ==
        q_len``, ``kv_lens == kv_len``, ``block_tables`` range) is queried here
        once, and the resulting mask tensors are cached.  On CUDA every one of
        those queries was a host-device synchronisation, so doing them per layer
        (once per attention layer per step) dominated decode latency.

        Args:
            q_len: padded query width of this forward pass.
            cache: optional cache; when paged, block-table ids are validated once
                here instead of once per layer inside ``PagedKVCache.read``.

        Returns:
            The padded key/context width (``max(kv_lens)``).
        """
        kv_len = int(self.kv_lens.max()) if self.kv_lens.numel() else 0
        if cache is not None and self.block_tables is not None:
            if hasattr(cache, "num_blocks"):
                num_blocks = int(cache.num_blocks)
            else:
                num_blocks = int(self.block_tables.max()) + 1
            table_max = int(self.block_tables.max()) if self.block_tables.numel() else 0
            table_min = int(self.block_tables.min()) if self.block_tables.numel() else 0
            if table_max >= num_blocks or table_min < 0:
                raise IndexError(
                    f"block table ids out of range [0, {num_blocks}): min={table_min} max={table_max}"
                )
        if cache is not None and self.slot_mapping.numel():
            num_slots = getattr(cache, "num_slots", None)
            if num_slots is not None:
                slot_min = int(self.slot_mapping.min())
                slot_max = int(self.slot_mapping.max())
                if slot_max >= int(num_slots) or slot_min < 0:
                    raise IndexError(
                        f"slot_mapping out of bounds: min={slot_min} max={slot_max} num_slots={num_slots}"
                    )
        key = (q_len, kv_len)
        if self._prepared_for != key:
            self._prepared_for = key
            self._prepared_uniform = bool((self.q_lens == q_len).all()) and bool(
                (self.kv_lens == kv_len).all()
            )
            self._boolean_masks.clear()
            self._additive_masks.clear()
        return kv_len

    def prepared_kv_len(self) -> int | None:
        """The context width cached by the last :meth:`prepare` call."""
        return None if self._prepared_for is None else self._prepared_for[1]

    def uniform_batch(self, q_len: int, kv_len: int) -> bool:
        """Whether every row is full-length at this ``(q_len, kv_len)``."""
        if self._prepared_for != (q_len, kv_len):
            self.prepare(q_len)
        if self._prepared_for != (q_len, kv_len):
            return False
        return self._prepared_uniform

    def boolean_mask(self, q_len: int, kv_len: int) -> torch.Tensor | None:
        """Cached ``[B, 1, q_len, kv_len]`` bool mask for SDPA."""
        uniform = self.uniform_batch(q_len, kv_len)
        key = (q_len, kv_len)
        if key not in self._boolean_masks:
            from mini_llm_infra.kernels.mask import boolean_mask  # noqa: PLC0415

            self._boolean_masks[key] = boolean_mask(self.q_lens, self.kv_lens, q_len, kv_len, uniform=uniform)
        return self._boolean_masks[key]

    def additive_mask(self, q_len: int, kv_len: int, dtype: torch.dtype) -> torch.Tensor | None:
        """Cached ``[B, 1, q_len, kv_len]`` additive mask for the eager kernel."""
        uniform = self.uniform_batch(q_len, kv_len)
        key = (q_len, kv_len, dtype)
        if key not in self._additive_masks:
            from mini_llm_infra.kernels.mask import additive_mask  # noqa: PLC0415

            self._additive_masks[key] = additive_mask(
                self.q_lens, self.kv_lens, q_len, kv_len, dtype, uniform=uniform
            )
        return self._additive_masks[key]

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
