"""Physical block allocator.

The allocator is deliberately boring: a free-list of physical block ids, plus a
set of currently allocated ids.  It provides the three properties the spec
requires and the tests pin down:

1. ``allocate(n)`` is atomic -- it either returns ``n`` distinct block ids or
   raises :class:`OutOfBlocksError` with the pool unchanged.
2. ``free`` returns blocks to the pool exactly once; a second free raises.
3. Invariants are checkable at any time via :meth:`BlockAllocator.check_invariants`.

Allocation order is deterministic (lowest free id first), so scheduling traces
are reproducible across runs.
"""

from __future__ import annotations

import heapq


class OutOfBlocksError(RuntimeError):
    """Raised when the block pool cannot satisfy a request atomically."""


class BlockAllocator:
    """Fixed-size physical block pool.

    Args:
        num_blocks: total number of physical blocks (must be positive).

    A block id in ``[0, num_blocks)`` is either free or owned by at most one
    request at a time -- version 1 has no prefix sharing and no copy-on-write.
    """

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        self._num_blocks = num_blocks
        self._free: list[int] = list(range(num_blocks))
        self._allocated: set[int] = set()
        self._owner: dict[int, str] = {}
        self._refcounts: dict[int, int] = {}
        # Statistics for experiments: how many allocation attempts failed.
        self.failed_allocations = 0
        self.failed_allocation_requests = 0

    # -- queries ----------------------------------------------------------
    @property
    def num_blocks(self) -> int:
        return self._num_blocks

    @property
    def num_free_blocks(self) -> int:
        return len(self._free)

    @property
    def num_used_blocks(self) -> int:
        return len(self._allocated)

    @property
    def utilization(self) -> float:
        """Fraction of blocks currently allocated, in ``[0, 1]``."""
        return self.num_used_blocks / self._num_blocks

    def is_free(self, block_id: int) -> bool:
        return block_id not in self._allocated

    def owner_of(self, block_id: int) -> str | None:
        return self._owner.get(block_id)

    # -- allocation -------------------------------------------------------
    def allocate(self, num_blocks: int, owner: str | None = None) -> list[int]:
        """Allocate ``num_blocks`` blocks atomically.

        Raises:
            ValueError: if ``num_blocks`` is negative.
            OutOfBlocksError: if fewer than ``num_blocks`` blocks are free; the
                pool is left untouched.
        """
        if num_blocks < 0:
            raise ValueError(f"cannot allocate a negative number of blocks: {num_blocks}")
        if num_blocks == 0:
            return []
        if num_blocks > len(self._free):
            self.failed_allocations += 1
            self.failed_allocation_requests += num_blocks
            raise OutOfBlocksError(
                f"requested {num_blocks} blocks but only {len(self._free)} are free "
                f"(total={self._num_blocks}, owner={owner})"
            )
        block_ids = [heapq.heappop(self._free) for _ in range(num_blocks)]
        for block_id in block_ids:
            self._allocated.add(block_id)
            self._owner[block_id] = owner if owner is not None else ""
            self._refcounts[block_id] = 1
        return block_ids

    def refcount(self, block_id: int) -> int:
        """Number of live references to an allocated block (0 if free)."""
        if block_id < 0 or block_id >= self._num_blocks:
            raise ValueError(f"block id {block_id} out of range [0, {self._num_blocks})")
        return self._refcounts.get(block_id, 0)

    def retain(self, block_ids: list[int], owner: str | None = None) -> None:
        """Add one reference to each already-allocated block (prefix sharing)."""
        if owner is not None:
            for block_id in block_ids:
                existing = self._owner.get(block_id)
                if existing not in ("", owner):
                    raise ValueError(f"block {block_id} is owned by {existing!r}, cannot retain as {owner!r}")
        seen: set[int] = set()
        for block_id in block_ids:
            if not isinstance(block_id, int):
                raise TypeError(f"block ids must be ints, got {type(block_id).__name__}")
            if block_id < 0 or block_id >= self._num_blocks:
                raise ValueError(f"block id {block_id} out of range [0, {self._num_blocks})")
            if block_id in seen:
                raise ValueError(f"block id {block_id} listed twice in one retain() call")
            seen.add(block_id)
            if block_id not in self._allocated:
                raise ValueError(f"cannot retain free block {block_id}")
        for block_id in block_ids:
            self._refcounts[block_id] += 1

    def release(self, block_ids: list[int]) -> None:
        """Drop one reference per block; free only when the count reaches zero.

        Unlike :meth:`free`, this is the reference-counted path used by shared
        prefix-cache blocks.  Direct cache API callers keep the stricter
        ``free(owner=...)`` semantics.
        """
        seen: set[int] = set()
        for block_id in block_ids:
            if not isinstance(block_id, int):
                raise TypeError(f"block ids must be ints, got {type(block_id).__name__}")
            if block_id < 0 or block_id >= self._num_blocks:
                raise ValueError(f"block id {block_id} out of range [0, {self._num_blocks})")
            if block_id in seen:
                raise ValueError(f"block id {block_id} listed twice in one release() call")
            seen.add(block_id)
            if block_id not in self._allocated:
                raise ValueError(f"double release of block {block_id}")
        for block_id in block_ids:
            remaining = self._refcounts[block_id] - 1
            if remaining > 0:
                self._refcounts[block_id] = remaining
            else:
                self._allocated.discard(block_id)
                self._owner.pop(block_id, None)
                self._refcounts.pop(block_id, None)
                heapq.heappush(self._free, block_id)

    def free(self, block_ids: list[int], owner: str | None = None) -> None:
        """Return blocks to the pool.

        Raises:
            ValueError: on double-free or out-of-range ids; nothing is freed in
                that case (the check happens before any mutation).
        """
        seen: set[int] = set()
        for block_id in block_ids:
            if not isinstance(block_id, int):
                raise TypeError(f"block ids must be ints, got {type(block_id).__name__}")
            if block_id < 0 or block_id >= self._num_blocks:
                raise ValueError(f"block id {block_id} out of range [0, {self._num_blocks})")
            if block_id in seen:
                raise ValueError(f"block id {block_id} listed twice in one free() call")
            seen.add(block_id)
            if block_id not in self._allocated:
                raise ValueError(f"double free of block {block_id}")
            expected_owner = self._owner.get(block_id)
            if owner is not None and expected_owner not in ("", owner):
                raise ValueError(f"block {block_id} is owned by {expected_owner!r}, cannot free as {owner!r}")
        for block_id in block_ids:
            if self._refcounts.get(block_id, 0) != 1:
                raise ValueError(
                    f"block {block_id} is shared (refcount={self._refcounts.get(block_id)}); "
                    "use release() for the reference-counted path"
                )
        for block_id in block_ids:
            self._allocated.discard(block_id)
            self._owner.pop(block_id, None)
            self._refcounts.pop(block_id, None)
            heapq.heappush(self._free, block_id)

    def reset(self) -> None:
        """Return the pool to the all-free state (used between experiments)."""
        self._free = list(range(self._num_blocks))
        self._allocated.clear()
        self._owner.clear()
        self._refcounts.clear()
        self.failed_allocations = 0
        self.failed_allocation_requests = 0

    def check_invariants(self) -> None:
        """Assert internal consistency; called by property-based tests."""
        if len(self._free) != len(set(self._free)):
            raise AssertionError("free list contains duplicates")
        if self._allocated & set(self._free):
            raise AssertionError("a block is both free and allocated")
        if len(self._allocated) != self._num_blocks - len(self._free):
            raise AssertionError(
                f"accounting mismatch: allocated={len(self._allocated)} "
                f"free={len(self._free)} total={self._num_blocks}"
            )
        if sorted(self._free + list(self._allocated)) != list(range(self._num_blocks)):
            raise AssertionError("free + allocated does not partition the block space")
        if set(self._refcounts) != self._allocated:
            raise AssertionError("refcount table does not cover exactly the allocated blocks")
        if any(count < 1 for count in self._refcounts.values()):
            raise AssertionError("allocated block has non-positive refcount")

    def __repr__(self) -> str:
        return (
            f"BlockAllocator(total={self._num_blocks}, free={self.num_free_blocks}, "
            f"used={self.num_used_blocks})"
        )


class ContiguousBlockAllocator(BlockAllocator):
    """Allocator that only hands out *consecutive* runs of block ids.

    The contiguous cache maps a request onto one contiguous token region, so its
    block ids must be consecutive.  ``allocate`` therefore returns the first run
    of ``n`` adjacent free blocks -- this is the "contiguous reservation"
    baseline used in the paged-KV experiments.  It is generally unable to serve a
    later ``allocate`` call with the same pool as a paged allocator (that is the
    point: fragmentation is real and measurable).
    """

    def allocate(self, num_blocks: int, owner: str | None = None) -> list[int]:
        if num_blocks < 0:
            raise ValueError(f"cannot allocate a negative number of blocks: {num_blocks}")
        if num_blocks == 0:
            return []
        free_sorted = sorted(self._free)
        run_start = self._find_run(free_sorted, num_blocks)
        if run_start is None:
            self.failed_allocations += 1
            self.failed_allocation_requests += num_blocks
            raise OutOfBlocksError(
                f"no run of {num_blocks} consecutive free blocks "
                f"(largest free run < {num_blocks}, free={len(self._free)}, total={self._num_blocks}, "
                f"owner={owner})"
            )
        block_ids = list(range(run_start, run_start + num_blocks))
        for block_id in block_ids:
            self._free.remove(block_id)
            self._allocated.add(block_id)
            self._owner[block_id] = owner if owner is not None else ""
            self._refcounts[block_id] = 1
        return block_ids

    @staticmethod
    def _find_run(sorted_free: list[int], length: int) -> int | None:
        """Start of the lowest run of ``length`` consecutive ids, or ``None``."""
        index = 0
        while index < len(sorted_free):
            start = sorted_free[index]
            end = index
            while end + 1 < len(sorted_free) and sorted_free[end + 1] == sorted_free[end] + 1:
                end += 1
            if end - index + 1 >= length:
                return start
            index = end + 1
        return None
