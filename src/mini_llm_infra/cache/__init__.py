"""Cache factory.

Importing this module never touches CUDA/Triton; cache construction resolves the
device lazily through :func:`mini_llm_infra.utils.device.resolve_device`.
"""

from __future__ import annotations

from mini_llm_infra.cache.allocator import (
    BlockAllocator,
    ContiguousBlockAllocator,
    OutOfBlocksError,
)
from mini_llm_infra.cache.base import FlatSlotKVCache, KVCache, KVCacheView
from mini_llm_infra.cache.block_table import BlockTable
from mini_llm_infra.cache.contiguous import ContiguousKVCache
from mini_llm_infra.cache.paged import PagedKVCache
from mini_llm_infra.config import CacheConfig, ModelConfig

__all__ = [
    "BlockAllocator",
    "BlockTable",
    "ContiguousBlockAllocator",
    "ContiguousKVCache",
    "FlatSlotKVCache",
    "KVCache",
    "KVCacheView",
    "OutOfBlocksError",
    "PagedKVCache",
    "build_kv_cache",
    "build_block_allocator",
]


def build_kv_cache(cache_config: CacheConfig, model_config: ModelConfig) -> KVCache:
    """Instantiate the cache selected by ``cache_config.backend``."""
    if cache_config.backend == "contiguous":
        return ContiguousKVCache(cache_config, model_config)
    if cache_config.backend == "paged":
        return PagedKVCache(cache_config, model_config)
    raise ValueError(f"unknown cache backend {cache_config.backend!r}")


def build_block_allocator(cache_config: CacheConfig) -> BlockAllocator:
    """Allocator matching the cache backend.

    The contiguous backend must hand out *consecutive* blocks because a request's
    storage is one contiguous region; the paged backend is free to hand out any
    block id.
    """
    if cache_config.backend == "contiguous":
        return ContiguousBlockAllocator(cache_config.num_blocks)
    return BlockAllocator(cache_config.num_blocks)
