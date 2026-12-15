"""Contiguous KV cache: one fixed region per request.

Layout (logical)::

    storage: [num_layers, 2, max_num_seqs * max_seq_len, num_kv_heads, head_dim]
              viewed as [max_num_seqs, max_seq_len] per layer

A request occupies row ``slot_index`` (its batch position) and *reserves* the
whole row, which is exactly the memory behaviour the paged cache is meant to
improve on: a 32-token request still pays for ``max_seq_len`` slots.

Reads are pure views (``storage[:, :T].transpose``) -- no gather, no copy.  That
is the one structural advantage of contiguous storage, and the benchmarks measure
it honestly.
"""

from __future__ import annotations

import torch

from mini_llm_infra.cache.base import FlatSlotKVCache, KVCacheView
from mini_llm_infra.config import CacheConfig, ModelConfig


class ContiguousKVCache(FlatSlotKVCache):
    """Per-request contiguous KV storage."""

    storage_kind = "contiguous"

    def __init__(self, cache_config: CacheConfig, model_config: ModelConfig) -> None:
        if cache_config.backend != "contiguous":
            raise ValueError(f"ContiguousKVCache requires backend='contiguous', got {cache_config.backend!r}")
        if cache_config.max_seq_len is None:
            raise ValueError("contiguous cache requires CacheConfig.max_seq_len")
        self.max_num_seqs = cache_config.max_num_seqs
        self.max_seq_len = cache_config.max_seq_len
        super().__init__(cache_config, model_config, num_slots=self.max_num_seqs * self.max_seq_len)
        # Sanity: the configured pool must cover the per-request reservation.
        if cache_config.capacity_tokens < self.num_slots:
            raise ValueError(
                f"contiguous cache needs {self.num_slots} slots "
                f"(max_num_seqs={self.max_num_seqs} * max_seq_len={self.max_seq_len}) but the "
                f"pool only has {cache_config.capacity_tokens}"
            )

    def read(
        self,
        layer_idx: int,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor | None = None,  # noqa: ARG002 - paged-only argument
        *,
        length: int | None = None,
        validate: bool = True,
    ) -> KVCacheView:
        """Return ``[batch, num_kv_heads, max_seq_len_used, head_dim]`` views.

        ``block_tables`` is accepted for interface compatibility and ignored: a
        request's region is determined by its batch row, not by blocks.
        """
        self._check_layer(layer_idx)
        if validate:
            seq_lens = self._validate_seq_lens(seq_lens, self.max_seq_len)
        batch = int(seq_lens.numel())
        if batch > self.max_num_seqs:
            raise ValueError(f"batch size {batch} exceeds configured max_num_seqs {self.max_num_seqs}")
        if length is None:
            length = int(seq_lens.max()) if seq_lens.numel() else 0
        if length > self.max_seq_len:
            raise ValueError(f"length {length} exceeds max_seq_len {self.max_seq_len}")
        # ``storage[layer, 0]`` is a flat contiguous slot array; reshaping it to
        # [seqs, seq_len, heads, head_dim] makes a request's region a plain slice.
        flat_k = self.storage[layer_idx, 0].view(
            self.max_num_seqs, self.max_seq_len, self.num_kv_heads, self.head_dim
        )
        # Slice then move heads forward: a view, not a copy.
        k = flat_k[:batch, :length].transpose(1, 2)
        v = (
            self.storage[layer_idx, 1]
            .view(self.max_num_seqs, self.max_seq_len, self.num_kv_heads, self.head_dim)[:batch, :length]
            .transpose(1, 2)
        )
        return KVCacheView(k=k, v=v, seq_lens=seq_lens, storage=self.storage_kind)

    def region_for_slot(self, slot_index: int) -> tuple[int, int]:
        """Token slot range ``[start, end)`` owned by batch row ``slot_index``."""
        if not 0 <= slot_index < self.max_num_seqs:
            raise IndexError(f"slot_index {slot_index} out of range [0, {self.max_num_seqs})")
        return slot_index * self.max_seq_len, (slot_index + 1) * self.max_seq_len
