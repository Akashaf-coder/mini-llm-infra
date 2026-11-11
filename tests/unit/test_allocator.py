"""Allocator state machine: atomicity, double free, deterministic order, runs."""

from __future__ import annotations

import pytest

from mini_llm_infra.cache.allocator import (
    BlockAllocator,
    ContiguousBlockAllocator,
    OutOfBlocksError,
)


def test_allocate_and_free_accounting() -> None:
    allocator = BlockAllocator(4)
    ids = allocator.allocate(3, owner="a")
    assert ids == [0, 1, 2]
    assert allocator.num_free_blocks == 1
    assert allocator.num_used_blocks == 3
    assert allocator.utilization == pytest.approx(0.75)
    allocator.free(ids, owner="a")
    assert allocator.num_free_blocks == 4
    allocator.check_invariants()


def test_allocation_is_atomic_on_failure() -> None:
    allocator = BlockAllocator(3)
    allocator.allocate(2)
    with pytest.raises(OutOfBlocksError, match="requested 2 blocks"):
        allocator.allocate(2)
    assert allocator.num_free_blocks == 1
    assert allocator.num_used_blocks == 2
    assert allocator.failed_allocations == 1
    allocator.check_invariants()


def test_zero_allocation_is_a_noop() -> None:
    allocator = BlockAllocator(2)
    assert allocator.allocate(0) == []
    assert allocator.num_free_blocks == 2


def test_double_free_raises_and_pool_is_unchanged() -> None:
    allocator = BlockAllocator(2)
    ids = allocator.allocate(1)
    allocator.free(ids)
    with pytest.raises(ValueError, match="double free"):
        allocator.free(ids)
    assert allocator.num_free_blocks == 2
    allocator.check_invariants()


def test_free_with_wrong_owner_raises() -> None:
    allocator = BlockAllocator(2)
    ids = allocator.allocate(1, owner="a")
    with pytest.raises(ValueError, match="owned by"):
        allocator.free(ids, owner="b")
    allocator.free(ids, owner="a")


def test_duplicate_id_in_single_free_raises() -> None:
    allocator = BlockAllocator(2)
    ids = allocator.allocate(1)
    with pytest.raises(ValueError, match="twice"):
        allocator.free([ids[0], ids[0]])


def test_out_of_range_ids_raise() -> None:
    allocator = BlockAllocator(2)
    with pytest.raises(ValueError, match="out of range"):
        allocator.free([5])
    with pytest.raises(ValueError, match="negative"):
        allocator.allocate(-1)


def test_allocation_order_is_deterministic() -> None:
    first = BlockAllocator(5)
    second = BlockAllocator(5)
    a = first.allocate(2)
    first.free([a[1]])
    assert first.allocate(1) == [1]
    assert second.allocate(2) == [0, 1]
    assert second.allocate(1) == [2]


def test_constructor_rejects_empty_pool() -> None:
    with pytest.raises(ValueError, match="num_blocks"):
        BlockAllocator(0)


def test_contiguous_allocator_returns_runs() -> None:
    allocator = ContiguousBlockAllocator(8)
    assert allocator.allocate(3) == [0, 1, 2]
    assert allocator.allocate(2) == [3, 4]
    allocator.free([1, 2])
    # Free ids are {1, 2, 5, 6, 7}: the first run of 3 starts at 5.
    assert allocator.allocate(3) == [5, 6, 7]
    assert allocator.allocate(2) == [1, 2]
    allocator.check_invariants()


def test_contiguous_allocator_fails_atomically() -> None:
    allocator = ContiguousBlockAllocator(4)
    allocator.allocate(3)
    allocator.free([1])
    # Free ids are {1, 3}: two free blocks but no adjacent pair.
    with pytest.raises(OutOfBlocksError, match="no run of 2"):
        allocator.allocate(2)
    assert allocator.num_free_blocks == 2
    allocator.check_invariants()


def test_reset_restores_pool() -> None:
    allocator = BlockAllocator(3)
    allocator.allocate(3)
    allocator.reset()
    assert allocator.num_free_blocks == 3
    assert allocator.failed_allocations == 0
    allocator.check_invariants()
