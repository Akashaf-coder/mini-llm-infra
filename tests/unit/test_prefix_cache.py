"""Block-level prefix cache: refcounts, LRU, and scheduler reuse."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache.allocator import BlockAllocator
from mini_llm_infra.cache.block_table import BlockTable
from mini_llm_infra.cache.prefix_cache import PrefixCache
from mini_llm_infra.config import CacheConfig, SchedulerConfig
from mini_llm_infra.request import Request, SamplingParams
from mini_llm_infra.scheduler.continuous import ContinuousScheduler


def test_allocator_reference_counts_protect_shared_blocks() -> None:
    allocator = BlockAllocator(4)
    block = allocator.allocate(1, owner="owner")[0]
    allocator.retain([block])
    assert allocator.refcount(block) == 2
    allocator.release([block])
    assert allocator.refcount(block) == 1
    assert allocator.num_free_blocks == 3
    allocator.release([block])
    assert allocator.refcount(block) == 0
    assert allocator.num_free_blocks == 4
    allocator.check_invariants()


def _table(allocator: BlockAllocator, request_id: str, blocks: int, block_size: int = 4) -> BlockTable:
    table = BlockTable(request_id, block_size, allocator)
    table.append_slots(blocks * block_size)
    return table


def test_prefix_cache_reuses_blocks_and_lru_evicts_unpinned_leaf() -> None:
    allocator = BlockAllocator(8)
    cache = PrefixCache(4, allocator, capacity_blocks=2)
    first_prompt = [1, 2, 3, 4, 5, 6, 7, 8]
    first = _table(allocator, "a", 2)
    assert cache.insert(first_prompt, first) == 2
    blocks, matched = cache.lookup(first_prompt)
    assert matched == 8
    assert blocks == first.physical_block_ids
    assert allocator.refcount(blocks[0]) == 2  # request table + cache entry

    # Pin the cached blocks while the owner table is alive, then fill with another prompt.
    second_prompt = [9, 10, 11, 12, 13, 14, 15, 16]
    second = _table(allocator, "b", 2)
    assert cache.insert(second_prompt, second) == 0  # all leaves pinned, cannot evict
    first.release()
    # Leaves are now unpinned; the second insertion evicts the oldest leaf and fits.
    assert cache.insert(second_prompt, second) == 2
    assert cache.stats["evictions"] >= 1
    assert cache.num_cached_blocks == 2
    allocator.check_invariants()


def test_scheduler_prefix_hit_skips_matched_prompt_prefix() -> None:
    cache_config = CacheConfig(
        block_size=4, num_blocks=12, dtype=torch.float32, backend="paged", device="cpu"
    )
    config = SchedulerConfig(
        max_num_seqs=2,
        max_num_batched_tokens=32,
        enable_prefix_cache=True,
        prefix_cache_blocks=4,
    )
    scheduler = ContinuousScheduler(config, cache_config, BlockAllocator(12))
    first = Request(
        request_id="a",
        prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        sampling_params=SamplingParams(max_new_tokens=4),
    )
    second = Request(
        request_id="b",
        prompt_token_ids=[1, 2, 3, 4, 21, 22, 23, 24],
        sampling_params=SamplingParams(max_new_tokens=4),
    )
    scheduler.add_request(first)
    out1 = scheduler.schedule()
    assert out1.prefill is not None and out1.prefill.q_lens.tolist() == [8]
    first_block = first.block_table.physical_block_ids[0]  # type: ignore[union-attr]

    # The first request's forward ran; the next schedule registers its prompt blocks
    # and admits the second request with a shared first block.
    scheduler.add_request(second)
    out2 = scheduler.schedule()
    assert out2.prefill is not None
    assert out2.prefill.request_ids == ["b"]
    assert out2.prefill.q_lens.tolist() == [4]
    assert out2.prefill.token_starts == [4]
    assert second.block_table is not None
    assert second.block_table.physical_block_ids[0] == first_block
    assert scheduler.stats["prefix_hits"] == 1
    assert scheduler.stats["prefix_tokens_reused"] == 4
    assert scheduler.stats["prefix_blocks_reused"] == 1
    assert scheduler.stats["prefix_blocks_inserted"] >= 2


def test_prefix_cache_is_disabled_by_default_and_requires_paged_backend() -> None:
    config = SchedulerConfig(max_num_seqs=2, max_num_batched_tokens=16)
    cache_config = CacheConfig(block_size=4, num_blocks=8, dtype=torch.float32, backend="paged", device="cpu")
    scheduler = ContinuousScheduler(config, cache_config, BlockAllocator(8))
    assert scheduler.prefix_cache is None

    bad = CacheConfig(
        block_size=4,
        num_blocks=8,
        dtype=torch.float32,
        backend="contiguous",
        device="cpu",
        max_num_seqs=2,
        max_seq_len=16,
    )
    bad_config = SchedulerConfig(max_num_seqs=2, max_num_batched_tokens=16, enable_prefix_cache=True)
    with pytest.raises(ValueError, match="paged"):
        ContinuousScheduler(bad_config, bad, BlockAllocator(8))


def test_scheduler_prefix_cache_eviction_releases_old_blocks() -> None:
    cache_config = CacheConfig(
        block_size=4, num_blocks=12, dtype=torch.float32, backend="paged", device="cpu"
    )
    config = SchedulerConfig(
        max_num_seqs=1,
        max_num_batched_tokens=16,
        enable_prefix_cache=True,
        prefix_cache_blocks=1,
    )
    scheduler = ContinuousScheduler(config, cache_config, BlockAllocator(12))
    first = Request(
        request_id="a",
        prompt_token_ids=[1, 2, 3, 4, 5, 6, 7, 8],
        sampling_params=SamplingParams(max_new_tokens=1),
    )
    scheduler.add_request(first)
    out = scheduler.schedule()
    assert out.prefill is not None
    scheduler.finish_request(first)  # publishes one leaf, then releases request refs
    assert scheduler.prefix_cache is not None
    assert scheduler.prefix_cache.num_cached_blocks == 1
    assert scheduler.stats["prefix_blocks_inserted"] == 1

    second = Request(
        request_id="b",
        prompt_token_ids=[9, 10, 11, 12, 13, 14, 15, 16],
        sampling_params=SamplingParams(max_new_tokens=1),
    )
    scheduler.add_request(second)
    out2 = scheduler.schedule()
    assert out2.prefill is not None and out2.prefill.q_lens.tolist() == [8]
    scheduler.finish_request(second)
    assert scheduler.stats["prefix_evictions"] >= 1
    assert scheduler.prefix_cache.num_cached_blocks == 1
    assert scheduler.allocator.num_used_blocks == 1  # only the new cache entry remains
    scheduler.allocator.check_invariants()
