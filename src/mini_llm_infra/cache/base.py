"""KV cache interface and the shared flat-slot storage implementation.

Two implementations live in this package:

* :class:`~mini_llm_infra.cache.contiguous.ContiguousKVCache` -- each request
  owns a fixed contiguous region of ``max_seq_len`` slots.
* :class:`~mini_llm_infra.cache.paged.PagedKVCache` -- requests own arbitrary
  physical blocks chained by a block table.

Both share the exact same physical storage layout, which is what makes the
contiguous/paged comparison meaningful::

    storage: [num_layers, 2, num_slots, num_kv_heads, head_dim]
             ^^^^^^^^^^  ^
             layer      0 = key, 1 = value

A *slot* holds exactly ``block_size`` tokens for K and V of one layer.  Writing
is therefore identical for both backends (a scatter into flat slots); only
reading differs (contiguous slice vs. block-table gather).

Invariants enforced here:

* ``write`` and ``read`` never silently guess a layout: rank, dtype and device
  are checked and mismatches raise with context.
* ``slot_mapping`` must be a 1-D ``torch.long`` tensor with unique ids inside the
  pool.
* ``read`` never mutates storage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from mini_llm_infra.config import CacheConfig, ModelConfig
from mini_llm_infra.utils.device import resolve_device


@dataclass
class KVCacheView:
    """A read-only view of attended K/V for a batch.

    Attributes:
        k: ``[batch, num_kv_heads, max_len, head_dim]``
        v: same shape/dtype as ``k``
        seq_lens: ``[batch]`` number of *valid* cached tokens per request
            (``<= max_len``).  Rows beyond ``seq_lens[i]`` contain garbage or
            zeros and must be masked out by the attention backend.
        padded: ``True`` when ``max_len > seq_lens.max()``, i.e. the caller must
            build an attention mask.
        storage: ``"contiguous"`` or ``"paged"`` -- recorded so benchmarks and
            traces can attribute copy cost to gather.
    """

    k: torch.Tensor
    v: torch.Tensor
    seq_lens: torch.Tensor
    storage: str = "contiguous"

    @property
    def max_len(self) -> int:
        return int(self.k.shape[2])

    @property
    def padded(self) -> bool:
        """True when at least one request is shorter than the padded width."""
        return bool(int(self.seq_lens.min().item()) < self.max_len) if self.seq_lens.numel() else False


@runtime_checkable
class KVCache(Protocol):
    """Storage contract shared by contiguous and paged caches."""

    num_layers: int
    num_kv_heads: int
    head_dim: int
    block_size: int
    num_blocks: int
    dtype: torch.dtype
    device: torch.device
    storage_kind: str

    def write(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        validate: bool = True,
    ) -> None:
        """Scatter new K/V for one layer.

        Args:
            layer_idx: layer index in ``[0, num_layers)``.
            key: ``[num_tokens, num_kv_heads, head_dim]``,
                dtype ``self.dtype``, device ``self.device``.
            value: same shape/dtype as ``key``.
            slot_mapping: ``[num_tokens]`` ``torch.long`` flat slot ids.
        """

    def read(
        self,
        layer_idx: int,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor | None = None,
        *,
        length: int | None = None,
        validate: bool = True,
    ) -> KVCacheView:
        """Read the physical slots owned by a batch of requests for one layer."""

    def reset(self) -> None:
        """Zero the pool; used between independent benchmark runs."""

    def memory_bytes(self) -> int:
        """Bytes actually allocated for the pool."""


class FlatSlotKVCache:
    """Shared flat-slot storage with scatter-write semantics.

    Subclasses only implement :meth:`read`.
    """

    storage_kind: str = "flat"

    def __init__(
        self,
        cache_config: CacheConfig,
        model_config: ModelConfig,
        *,
        num_slots: int | None = None,
    ) -> None:
        self.block_size = cache_config.block_size
        self.num_blocks = cache_config.num_blocks
        self.num_layers = model_config.num_layers
        self.num_kv_heads = model_config.num_kv_heads
        self.head_dim = model_config.head_dim
        self.dtype = cache_config.dtype
        self.device = resolve_device(cache_config.device)
        self.num_slots = cache_config.capacity_tokens if num_slots is None else num_slots
        if self.num_slots > cache_config.capacity_tokens:
            raise ValueError(
                f"num_slots={self.num_slots} exceeds configured pool capacity {cache_config.capacity_tokens}"
            )

        self.storage = torch.zeros(
            (
                self.num_layers,
                2,
                self.num_slots,
                self.num_kv_heads,
                self.head_dim,
            ),
            dtype=self.dtype,
            device=self.device,
        )

    # -- introspection ----------------------------------------------------
    def memory_bytes(self) -> int:
        return self.storage.numel() * self.storage.element_size()

    def _check_layer(self, layer_idx: int) -> None:
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_layers})")

    # -- write ------------------------------------------------------------
    def write(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        validate: bool = True,
    ) -> None:
        self._check_layer(layer_idx)
        if key.shape != value.shape:
            raise ValueError(f"key shape {tuple(key.shape)} != value shape {tuple(value.shape)}")
        if key.dim() != 3:
            raise ValueError(
                f"expected key/value [num_tokens, num_kv_heads, head_dim], got {tuple(key.shape)}"
            )
        if key.shape[1] != self.num_kv_heads or key.shape[2] != self.head_dim:
            raise ValueError(
                f"key shape {tuple(key.shape)} does not match cache geometry "
                f"[N, {self.num_kv_heads}, {self.head_dim}]"
            )
        if slot_mapping.dim() != 1:
            raise ValueError(f"slot_mapping must be 1-D, got shape {tuple(slot_mapping.shape)}")
        if slot_mapping.numel() != key.shape[0]:
            raise ValueError(
                f"slot_mapping has {slot_mapping.numel()} entries but key has {key.shape[0]} tokens"
            )
        if slot_mapping.numel() == 0:
            return
        if slot_mapping.dtype != torch.long:
            raise TypeError(f"slot_mapping must be torch.long, got {slot_mapping.dtype}")
        if slot_mapping.device != self.device:
            slot_mapping = slot_mapping.to(self.device)
        if validate and (int(slot_mapping.max()) >= self.num_slots or int(slot_mapping.min()) < 0):
            raise IndexError(
                f"slot_mapping out of bounds: min={int(slot_mapping.min())} "
                f"max={int(slot_mapping.max())} num_slots={self.num_slots}"
            )

        flat = self.storage[layer_idx]
        flat[0].index_copy_(0, slot_mapping, key.to(self.dtype))
        flat[1].index_copy_(0, slot_mapping, value.to(self.dtype))

    # -- read (implemented by subclasses) ---------------------------------
    def read(
        self,
        layer_idx: int,
        seq_lens: torch.Tensor,
        block_tables: torch.Tensor | None = None,
        *,
        length: int | None = None,
        validate: bool = True,
    ) -> KVCacheView:
        raise NotImplementedError

    def reset(self) -> None:
        self.storage.zero_()

    # -- helpers ----------------------------------------------------------
    def _flat_layer(self, layer_idx: int, kv: int) -> torch.Tensor:
        return self.storage[layer_idx, kv]

    @staticmethod
    def _validate_seq_lens(seq_lens: torch.Tensor, limit: int) -> torch.Tensor:
        if seq_lens.dim() != 1:
            raise ValueError(f"seq_lens must be 1-D, got shape {tuple(seq_lens.shape)}")
        if seq_lens.numel() == 0:
            raise ValueError("seq_lens must contain at least one request")
        if int(seq_lens.max()) > limit:
            raise ValueError(f"seq_lens max {int(seq_lens.max())} exceeds capacity {limit}")
        if int(seq_lens.min()) < 0:
            raise ValueError("seq_lens must be non-negative")
        return seq_lens
