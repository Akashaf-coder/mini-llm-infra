"""Paged KV cache: physical blocks chained through a block table.

Layout::

    storage: [num_layers, 2, num_blocks * block_size, num_kv_heads, head_dim]

Slot id for logical position ``p`` of a request::

    slot = block_table[p // block_size] * block_size + (p % block_size)

Reading gathers the request's blocks into a dense
``[batch, num_kv_heads, max_len, head_dim]`` tensor and is then masked to
``seq_lens``.  Version 1 gathers first and only then runs the attention kernel --
the gather cost is a deliberate, measured trade-off, not an accident.  A kernel
that reads pages directly (``varlen`` paged attention) is future work and is
listed in ``docs/roadmap.md``.
"""

from __future__ import annotations

import torch

from mini_llm_infra.cache.base import FlatSlotKVCache, KVCacheView
from mini_llm_infra.config import CacheConfig, ModelConfig


class PagedKVCache(FlatSlotKVCache):
    """Block-paged KV storage with a contiguous gather read path."""

    storage_kind = "paged"

    def __init__(self, cache_config: CacheConfig, model_config: ModelConfig) -> None:
        if cache_config.backend != "paged":
            raise ValueError(f"PagedKVCache requires backend='paged', got {cache_config.backend!r}")
        super().__init__(cache_config, model_config)

    def read(
        self,
        layer_idx: int,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor | None = None,
        *,
        length: int | None = None,
        validate: bool = True,
    ) -> KVCacheView:
        """Gather the physical blocks of each request into a dense view."""
        self._check_layer(layer_idx)
        if block_tables is None:
            raise ValueError(
                "paged cache read requires block_tables [batch, num_blocks]; "
                "the physical location of logical tokens is not derivable from seq_lens alone"
            )
        if validate:
            seq_lens = self._validate_seq_lens(seq_lens, self.num_slots)
        batch = int(seq_lens.numel())
        if block_tables.dim() != 2 or block_tables.shape[0] != batch:
            raise ValueError(
                f"block_tables must be [batch={batch}, num_blocks], got {tuple(block_tables.shape)}"
            )
        if length is None:
            length = int(seq_lens.max()) if seq_lens.numel() else 0
        if length > self.num_slots:
            raise ValueError(f"length {length} exceeds capacity {self.num_slots}")
        if length == 0:
            empty = torch.empty(
                (batch, self.num_kv_heads, 0, self.head_dim), dtype=self.dtype, device=self.device
            )
            return KVCacheView(k=empty, v=empty, seq_lens=seq_lens, storage=self.storage_kind)

        blocks_per_req = (length + self.block_size - 1) // self.block_size
        if block_tables.shape[1] < blocks_per_req:
            raise ValueError(
                f"block_tables has {block_tables.shape[1]} columns but {blocks_per_req} are needed "
                f"to cover {length} tokens (block_size={self.block_size})"
            )
        tables = block_tables[:, :blocks_per_req].to(device=self.device, dtype=torch.long)
        if validate and (int(tables.max()) >= self.num_blocks or int(tables.min()) < 0):
            raise IndexError(
                f"block table ids out of range [0, {self.num_blocks}): "
                f"min={int(tables.min())} max={int(tables.max())}"
            )

        offsets = torch.arange(self.block_size, device=self.device)
        slots = (tables.unsqueeze(-1) * self.block_size + offsets.view(1, 1, -1)).reshape(
            batch, blocks_per_req * self.block_size
        )[:, :length]

        flat = self.storage[layer_idx]
        k = flat[0][slots].transpose(1, 2)
        v = flat[1][slots].transpose(1, 2)
        return KVCacheView(k=k, v=v, seq_lens=seq_lens, storage=self.storage_kind)

    def gather_bytes(self, seq_lens: torch.Tensor) -> int:
        """Bytes copied by one :meth:`read` call for this batch (gather overhead)."""
        total_tokens = int(seq_lens.sum())
        return 2 * total_tokens * self.num_kv_heads * self.head_dim * self.storage.element_size()
