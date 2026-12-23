"""Per-request logical -> physical block mapping.

A :class:`BlockTable` is the only place where "token position" is translated into
"physical slot".  Getting this wrong is the classic paged-attention bug, so the
mapping is centralised and unit tested:

    physical_block_id = block_table[position // block_size]
    block_offset      = position % block_size
    slot              = physical_block_id * block_size + block_offset

Block *ids* are not required to be contiguous; only the list order matters (it
defines logical block order).
"""

from __future__ import annotations

import torch

from mini_llm_infra.cache.allocator import BlockAllocator


class BlockTable:
    """Logical block table for a single request.

    Args:
        request_id: owning request (used in error messages and allocator stats).
        block_size: tokens per physical block.
        allocator: shared pool from which physical blocks are taken.
        capacity_blocks: optional cap, typically ``allocator.num_blocks``.

    Attributes:
        physical_block_ids: logical order -> physical block id.
        num_tokens: number of tokens whose K/V has been *reserved* in this table.
    """

    def __init__(
        self,
        request_id: str,
        block_size: int,
        allocator: BlockAllocator,
        capacity_blocks: int | None = None,
        preallocate_blocks: int = 0,
        prefix_blocks: list[int] | None = None,
    ) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        self.request_id = request_id
        self.block_size = block_size
        self.allocator = allocator
        self.capacity_blocks = capacity_blocks if capacity_blocks is not None else allocator.num_blocks
        self.physical_block_ids: list[int] = []
        self.num_tokens = 0
        self._released = False
        if prefix_blocks:
            if preallocate_blocks:
                raise ValueError("prefix_blocks and preallocate_blocks cannot be combined")
            if len(prefix_blocks) > self.capacity_blocks:
                raise ValueError(
                    f"prefix_blocks={len(prefix_blocks)} exceeds capacity_blocks={self.capacity_blocks}"
                )
            if len(set(prefix_blocks)) != len(prefix_blocks):
                raise ValueError("prefix_blocks contains duplicate block ids")
            for block_id in prefix_blocks:
                if self.allocator.refcount(block_id) <= 0:
                    raise ValueError(f"prefix block {block_id} is not allocated")
            # A table owns one reference; the prefix cache owns another.
            self.allocator.retain(prefix_blocks, owner=None)
            self.physical_block_ids = list(prefix_blocks)
            self.num_tokens = len(prefix_blocks) * block_size
        # Contiguous storage must reserve the full region up-front.
        self.preallocated = preallocate_blocks > 0
        if preallocate_blocks:
            if preallocate_blocks > self.capacity_blocks:
                raise ValueError(
                    f"preallocate_blocks={preallocate_blocks} exceeds capacity_blocks="
                    f"{self.capacity_blocks} for {request_id!r}"
                )
            self.physical_block_ids = allocator.allocate(preallocate_blocks, owner=request_id)
            self.capacity_blocks = preallocate_blocks

    # -- geometry ---------------------------------------------------------
    @property
    def num_blocks(self) -> int:
        return len(self.physical_block_ids)

    @property
    def num_physical_slots(self) -> int:
        """Allocated capacity in tokens (``num_blocks * block_size``)."""
        return self.num_blocks * self.block_size

    def blocks_needed(self, num_tokens: int) -> int:
        return (num_tokens + self.block_size - 1) // self.block_size

    # -- growth -----------------------------------------------------------
    def extra_blocks_for(self, total_tokens: int) -> int:
        """Blocks that would have to be allocated for ``total_tokens`` cached tokens."""
        needed = self.blocks_needed(total_tokens)
        return max(0, needed - self.num_blocks)

    def can_grow(self, total_tokens: int) -> bool:
        """Whether growing to ``total_tokens`` is possible without touching the pool."""
        if self._released:
            raise RuntimeError(f"BlockTable for {self.request_id!r} has been released")
        needed = self.blocks_needed(total_tokens)
        if needed > self.capacity_blocks:
            return False
        extra = max(0, needed - self.num_blocks)
        return extra <= self.allocator.num_free_blocks

    def append_slots(self, num_tokens: int) -> torch.Tensor:
        """Reserve storage for the next ``num_tokens`` tokens.

        Returns the flat slot ids for exactly those new tokens (device CPU,
        ``torch.long``).  ``self.num_tokens`` advances, so calling this twice
        with the same arguments reserves two different token ranges.

        Raises:
            OutOfBlocksError: if the pool lacks blocks; nothing is allocated.
            RuntimeError: if the table has been released.
        """
        if self._released:
            raise RuntimeError(f"BlockTable for {self.request_id!r} has been released")
        if num_tokens < 0:
            raise ValueError(f"cannot append negative tokens: {num_tokens}")
        if num_tokens == 0:
            return torch.empty(0, dtype=torch.long)

        old_tokens = self.num_tokens
        new_tokens = old_tokens + num_tokens
        needed_blocks = self.blocks_needed(new_tokens)
        extra_blocks = needed_blocks - self.num_blocks

        if extra_blocks > 0:
            if needed_blocks > self.capacity_blocks:
                raise RuntimeError(
                    f"request {self.request_id!r} needs {needed_blocks} blocks for {new_tokens} "
                    f"tokens but capacity_blocks={self.capacity_blocks}"
                )
            # Atomic: allocate() raises without touching the pool on failure.
            new_ids = self.allocator.allocate(extra_blocks, owner=self.request_id)
            self.physical_block_ids.extend(new_ids)

        self.num_tokens = new_tokens
        return self.slots_for(old_tokens, new_tokens)

    def slots_for(self, start: int, end: int) -> torch.Tensor:
        """Slot ids for token positions ``[start, end)`` (must be reserved)."""
        if start < 0 or end > self.num_tokens or start > end:
            raise IndexError(
                f"slot range [{start}, {end}) is outside reserved range "
                f"[0, {self.num_tokens}) for request {self.request_id!r}"
            )
        if start == end:
            return torch.empty(0, dtype=torch.long)
        positions = torch.arange(start, end, dtype=torch.long)
        logical_blocks = torch.div(positions, self.block_size, rounding_mode="floor")
        offsets = positions % self.block_size
        physical = torch.tensor(self.physical_block_ids, dtype=torch.long)[logical_blocks]
        return physical * self.block_size + offsets

    def truncate(self, num_tokens: int) -> None:
        """Shrink the reservation to ``num_tokens``, freeing trailing blocks."""
        if self._released:
            raise RuntimeError(f"BlockTable for {self.request_id!r} has been released")
        if num_tokens < 0:
            raise ValueError(f"cannot truncate to negative tokens: {num_tokens}")
        if num_tokens > self.num_tokens:
            raise ValueError(
                f"truncate target {num_tokens} > reserved {self.num_tokens} for {self.request_id!r}"
            )
        if self.preallocated:
            # The region is reserved for the request's whole lifetime.
            self.num_tokens = num_tokens
            return
        keep_blocks = self.blocks_needed(num_tokens)
        dropped = self.physical_block_ids[keep_blocks:]
        if dropped:
            self.allocator.release(dropped)
            self.physical_block_ids = self.physical_block_ids[:keep_blocks]
        self.num_tokens = num_tokens

    # -- teardown ---------------------------------------------------------
    def release(self) -> None:
        """Return every physical block to the pool (idempotent)."""
        if self._released:
            return
        if self.physical_block_ids:
            self.allocator.release(self.physical_block_ids)
        self.physical_block_ids = []
        self.num_tokens = 0
        self._released = True

    def check_invariants(self) -> None:
        expected_blocks = self.capacity_blocks if self.preallocated else self.blocks_needed(self.num_tokens)
        if len(self.physical_block_ids) != expected_blocks:
            raise AssertionError(
                f"request {self.request_id!r}: {len(self.physical_block_ids)} blocks for "
                f"{self.num_tokens} tokens, expected {expected_blocks}"
            )
        if len(set(self.physical_block_ids)) != len(self.physical_block_ids):
            raise AssertionError(f"request {self.request_id!r}: duplicate physical block ids")

    # -- batch export -----------------------------------------------------
    def block_table_tensor(self, max_blocks: int | None = None, pad_value: int = 0) -> torch.Tensor:
        """``[max_blocks]`` ``torch.long`` table; unused entries hold ``pad_value``."""
        max_blocks = max_blocks if max_blocks is not None else self.num_blocks
        if max_blocks < self.num_blocks:
            raise ValueError(
                f"max_blocks={max_blocks} smaller than table size {self.num_blocks} for {self.request_id!r}"
            )
        out = torch.full((max_blocks,), pad_value, dtype=torch.long)
        if self.physical_block_ids:
            out[: self.num_blocks] = torch.tensor(self.physical_block_ids, dtype=torch.long)
        return out

    def __repr__(self) -> str:
        return f"BlockTable({self.request_id!r}, tokens={self.num_tokens}, blocks={self.physical_block_ids})"
