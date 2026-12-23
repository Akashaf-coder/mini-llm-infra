"""Block-level prefix cache for shared prompt prefixes.

Only complete blocks are cached: a block's key is the hash of its *parent* key
and its exact token ids.  The parent chain means matching always starts at token
zero, so a shared block can never be attached to an unrelated prefix.  Blocks
are reference counted by :class:`BlockAllocator`: a cache entry pins its block
and a request's block table holds another reference.  Eviction removes only
unpinned leaf entries (oldest first, LRU order on lookups/inserts).
"""

from __future__ import annotations

import hashlib
import struct
from collections import OrderedDict

from mini_llm_infra.cache.allocator import BlockAllocator
from mini_llm_infra.cache.block_table import BlockTable


class PrefixCache:
    """Content-addressed cache of complete promp-prefix blocks.

    Args:
        block_size: tokens per physical block.
        allocator: refcounted block allocator shared with request block tables.
        capacity_blocks: maximum number of blocks held by the cache itself.
    """

    def __init__(self, block_size: int, allocator: BlockAllocator, capacity_blocks: int) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        if capacity_blocks < 0:
            raise ValueError(f"capacity_blocks must be non-negative, got {capacity_blocks}")
        if capacity_blocks > allocator.num_blocks:
            raise ValueError(
                f"capacity_blocks={capacity_blocks} exceeds allocator blocks={allocator.num_blocks}"
            )
        self.block_size = block_size
        self.allocator = allocator
        self.capacity_blocks = capacity_blocks
        self._entries: OrderedDict[bytes, int] = OrderedDict()
        self._parents: dict[bytes, bytes] = {}
        self._children: dict[bytes, set[bytes]] = {}
        self.stats = {"insertions": 0, "evictions": 0}

    @property
    def num_cached_blocks(self) -> int:
        return len(self._entries)

    def _key(self, parent: bytes, tokens: list[int]) -> bytes:
        digest = hashlib.blake2b(digest_size=16)
        digest.update(parent)
        digest.update(struct.pack(f"<{len(tokens)}I", *tokens))
        return digest.digest()

    def lookup(self, prompt_token_ids: list[int]) -> tuple[list[int], int]:
        """Return ``(physical_blocks, matched_tokens)`` for the longest full prefix."""
        blocks: list[int] = []
        parent = b""
        for index in range(len(prompt_token_ids) // self.block_size):
            tokens = prompt_token_ids[index * self.block_size : (index + 1) * self.block_size]
            key = self._key(parent, tokens)
            block_id = self._entries.get(key)
            if block_id is None:
                break
            self._entries.move_to_end(key)
            blocks.append(block_id)
            parent = key
        return blocks, len(blocks) * self.block_size

    def insert(self, prompt_token_ids: list[int], block_table: BlockTable) -> int:
        """Publish complete prompt blocks of a prefilled request.

        Existing entries are reused (and refreshed in LRU order) without adding a
        duplicate reference.  Returns the number of newly inserted blocks.
        """
        inserted = 0
        parent = b""
        full_blocks = len(prompt_token_ids) // self.block_size
        if full_blocks > block_table.num_blocks:
            raise ValueError(
                f"block table has {block_table.num_blocks} blocks but prompt needs {full_blocks}"
            )
        for index in range(full_blocks):
            key = self._key(
                parent,
                prompt_token_ids[index * self.block_size : (index + 1) * self.block_size],
            )
            if key in self._entries:
                self._entries.move_to_end(key)
                parent = key
                continue
            if len(self._entries) >= self.capacity_blocks and not self._evict_one():
                break
            block_id = block_table.physical_block_ids[index]
            self.allocator.retain([block_id])
            self._entries[key] = block_id
            self._parents[key] = parent
            self._children.setdefault(parent, set()).add(key)
            self._children.setdefault(key, set())
            self.stats["insertions"] += 1
            inserted += 1
            parent = key
        return inserted

    def _evict_one(self) -> bool:
        """Evict the least-recently-used *unpinned leaf* block, if any."""
        for key in list(self._entries):
            if self._children.get(key):
                continue
            block_id = self._entries[key]
            if self.allocator.refcount(block_id) != 1:
                continue  # pinned by a live request; skip it
            del self._entries[key]
            parent = self._parents.pop(key, b"")
            self._children.pop(key, None)
            children = self._children.get(parent)
            if children is not None:
                children.discard(key)
                if not children and parent != b"":
                    self._children.pop(parent, None)
            self.allocator.release([block_id])
            self.stats["evictions"] += 1
            return True
        return False

    def reset(self) -> None:
        """Drop all cache metadata (used with allocator.reset between runs)."""
        self._entries.clear()
        self._parents.clear()
        self._children.clear()
        self.stats["insertions"] = 0
        self.stats["evictions"] = 0
