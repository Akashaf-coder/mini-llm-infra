"""Logical -> physical slot mapping and block lifecycle."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache.allocator import BlockAllocator, OutOfBlocksError
from mini_llm_infra.cache.block_table import BlockTable


def _table(allocator: BlockAllocator, block_size: int = 4, request_id: str = "a") -> BlockTable:
    return BlockTable(request_id, block_size, allocator)


def test_slot_mapping_formula() -> None:
    allocator = BlockAllocator(8)
    table = _table(allocator)
    slots = table.append_slots(6)
    assert table.physical_block_ids == [0, 1]
    # slot = block * block_size + offset
    assert slots.tolist() == [0, 1, 2, 3, 4, 5]
    assert table.num_tokens == 6
    table.check_invariants()


def test_incremental_append_uses_correct_offsets() -> None:
    allocator = BlockAllocator(8)
    table = _table(allocator)
    assert table.append_slots(3).tolist() == [0, 1, 2]
    assert table.append_slots(3).tolist() == [3, 4, 5]
    assert table.physical_block_ids == [0, 1]
    assert table.num_blocks == 2


def test_non_contiguous_physical_blocks() -> None:
    allocator = BlockAllocator(8)
    first = _table(allocator, request_id="a")
    first.append_slots(4)  # blocks [0]
    second = _table(allocator, request_id="b")
    second.append_slots(4)  # blocks [1]
    second.append_slots(4)  # blocks [2] (heap gives the lowest free id)
    allocator.free([1], owner="b")
    third = _table(allocator, request_id="c")
    # c reuses the freed id 1 first, then the next free id 3: non-contiguous blocks.
    assert third.append_slots(4).tolist() == [4, 5, 6, 7]
    assert third.append_slots(4).tolist() == [12, 13, 14, 15]
    assert third.physical_block_ids == [1, 3]
    third.check_invariants()


def test_truncate_releases_trailing_blocks() -> None:
    allocator = BlockAllocator(8)
    table = _table(allocator)
    table.append_slots(9)  # 3 blocks
    assert table.num_blocks == 3
    table.truncate(5)  # 2 blocks needed
    assert table.num_blocks == 2
    assert table.num_tokens == 5
    assert allocator.num_free_blocks == 6
    table.truncate(0)
    assert table.num_blocks == 0
    assert allocator.num_free_blocks == 8
    table.check_invariants()


def test_truncate_beyond_reserved_raises() -> None:
    table = _table(BlockAllocator(4))
    table.append_slots(2)
    with pytest.raises(ValueError, match="truncate target"):
        table.truncate(3)


def test_release_is_idempotent_and_blocks_further_use() -> None:
    allocator = BlockAllocator(8)
    table = _table(allocator)
    table.append_slots(5)
    table.release()
    assert allocator.num_free_blocks == 8
    table.release()  # idempotent, no double free
    with pytest.raises(RuntimeError, match="released"):
        table.append_slots(1)


def test_capacity_limit_raises_with_context() -> None:
    allocator = BlockAllocator(8)
    table = BlockTable("a", 4, allocator, capacity_blocks=2)
    table.append_slots(8)
    with pytest.raises(RuntimeError, match="capacity_blocks=2"):
        table.append_slots(1)


def test_pool_exhaustion_is_atomic() -> None:
    allocator = BlockAllocator(2)
    # Capacity exceeds the pool on purpose so the allocator, not the table, fails.
    table = BlockTable("a", 4, allocator, capacity_blocks=8)
    table.append_slots(4)
    with pytest.raises(OutOfBlocksError):
        table.append_slots(8)  # would need 3 blocks, 1 free
    assert table.num_tokens == 4
    assert allocator.num_used_blocks == 1
    allocator.check_invariants()


def test_can_grow_reflects_pool_and_capacity() -> None:
    allocator = BlockAllocator(2)
    table = BlockTable("a", 4, allocator, capacity_blocks=3)
    table.append_slots(4)
    assert table.can_grow(8) is True  # second block available
    assert table.can_grow(12) is False  # needs a third block, pool empty
    assert table.extra_blocks_for(8) == 1
    assert table.extra_blocks_for(4) == 0


def test_preallocated_region_stays_reserved() -> None:
    allocator = BlockAllocator(8)
    table = BlockTable("a", 4, allocator, capacity_blocks=4, preallocate_blocks=4)
    assert allocator.num_used_blocks == 4
    assert table.num_tokens == 0
    assert table.append_slots(3).tolist() == [0, 1, 2]
    assert table.physical_block_ids == [0, 1, 2, 3]
    table.truncate(1)  # must not free the region
    assert table.physical_block_ids == [0, 1, 2, 3]
    assert allocator.num_free_blocks == 4
    table.release()
    assert allocator.num_free_blocks == 8


def test_block_table_tensor_padding() -> None:
    allocator = BlockAllocator(8)
    table = _table(allocator)
    table.append_slots(4)
    padded = table.block_table_tensor(max_blocks=4, pad_value=0)
    assert padded.tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError, match="smaller than table size"):
        table.block_table_tensor(max_blocks=0)


def test_slots_outside_reservation_raise() -> None:
    table = _table(BlockAllocator(4))
    table.append_slots(4)
    with pytest.raises(IndexError, match="outside reserved range"):
        table.slots_for(2, 6)
    assert table.slots_for(2, 2).numel() == 0


def test_slots_for_matches_append() -> None:
    table = _table(BlockAllocator(8))
    appended = table.append_slots(6)
    assert torch.equal(appended, table.slots_for(0, 6))
