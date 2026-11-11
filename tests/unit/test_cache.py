"""KV cache storage: write/read, isolation, padding and error handling."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache.allocator import BlockAllocator
from mini_llm_infra.cache.block_table import BlockTable
from mini_llm_infra.cache.contiguous import ContiguousKVCache
from mini_llm_infra.cache.paged import PagedKVCache
from mini_llm_infra.config import CacheConfig, ModelConfig


def _model_config(num_layers: int = 2, kv_heads: int = 2, head_dim: int = 4) -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        hidden_size=4 * head_dim,
        num_layers=num_layers,
        num_attention_heads=4,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        intermediate_size=32,
        max_position_embeddings=64,
    )


def _paged(num_blocks: int = 8, block_size: int = 4, model: ModelConfig | None = None) -> PagedKVCache:
    model = model or _model_config()
    config = CacheConfig(
        block_size=block_size,
        num_blocks=num_blocks,
        dtype=torch.float32,
        backend="paged",
        device="cpu",
    )
    return PagedKVCache(config, model)


def _contiguous(max_seqs: int = 2, max_seq_len: int = 16, block_size: int = 4) -> ContiguousKVCache:
    model = _model_config()
    config = CacheConfig(
        block_size=block_size,
        num_blocks=(max_seqs * max_seq_len) // block_size,
        dtype=torch.float32,
        backend="contiguous",
        device="cpu",
        max_num_seqs=max_seqs,
        max_seq_len=max_seq_len,
    )
    return ContiguousKVCache(config, model)


def test_memory_matches_config_formula() -> None:
    model = _model_config(num_layers=3, kv_heads=2, head_dim=8)
    config = CacheConfig(block_size=4, num_blocks=8, dtype=torch.float32, backend="paged")
    cache = PagedKVCache(config, model)
    assert cache.memory_bytes() == config.total_bytes(model)
    assert cache.memory_bytes() == 3 * 2 * 32 * 2 * 8 * 4


def test_paged_write_read_roundtrip() -> None:
    cache = _paged()
    allocator = BlockAllocator(8)
    table = BlockTable("a", 4, allocator)
    slots = table.append_slots(5)
    keys = torch.randn(5, cache.num_kv_heads, cache.head_dim)
    values = torch.randn(5, cache.num_kv_heads, cache.head_dim)
    cache.write(0, keys, values, slots)
    view = cache.read(0, torch.tensor([5]), table.block_table_tensor(4).unsqueeze(0))
    assert view.storage == "paged"
    assert torch.allclose(view.k[0], keys.transpose(0, 1))
    assert torch.allclose(view.v[0], values.transpose(0, 1))


def test_contiguous_write_read_roundtrip() -> None:
    cache = _contiguous()
    slots = torch.arange(3, dtype=torch.long)
    keys = torch.randn(3, cache.num_kv_heads, cache.head_dim)
    cache.write(0, keys, keys * 2, slots)
    view = cache.read(0, torch.tensor([3]))
    assert view.storage == "contiguous"
    assert torch.allclose(view.k[0], keys.transpose(0, 1))
    assert torch.allclose(view.v[0], (keys * 2).transpose(0, 1))


def test_layers_are_isolated() -> None:
    cache = _paged()
    allocator = BlockAllocator(8)
    table = BlockTable("a", 4, allocator)
    slots = table.append_slots(4)
    keys = torch.randn(4, cache.num_kv_heads, cache.head_dim)
    cache.write(0, keys, keys, slots)
    view = cache.read(1, torch.tensor([4]), table.block_table_tensor(4).unsqueeze(0))
    assert torch.all(view.k == 0)


def test_interleaved_blocks_do_not_mix_requests() -> None:
    """A and B own non-adjacent blocks; reads must still return their own tokens."""
    cache = _paged(num_blocks=8)
    allocator = BlockAllocator(8)
    table_a = BlockTable("a", 4, allocator)
    table_a.append_slots(4)  # block 0
    decoy = BlockTable("decoy", 4, allocator)
    decoy.append_slots(4)  # block 1
    table_a.append_slots(4)  # block 2 -> A is now [0, 2]: non-contiguous
    table_b = BlockTable("b", 4, allocator)
    table_b.append_slots(4)  # block 3
    decoy.release()

    assert table_a.physical_block_ids == [0, 2]
    assert table_b.physical_block_ids == [3]

    keys_a = torch.full((8, cache.num_kv_heads, cache.head_dim), 1.0)
    keys_b = torch.full((4, cache.num_kv_heads, cache.head_dim), 2.0)
    cache.write(0, keys_a, keys_a, table_a.slots_for(0, 8))
    cache.write(0, keys_b, keys_b, table_b.slots_for(0, 4))

    tables = torch.stack([table_a.block_table_tensor(2), table_b.block_table_tensor(2)])
    view = cache.read(0, torch.tensor([8, 4]), tables)
    assert torch.all(view.k[0, :, :8] == 1.0)
    assert torch.all(view.k[1, :, :4] == 2.0)


def test_read_pads_to_longest_request_and_flags_it() -> None:
    cache = _paged()
    allocator = BlockAllocator(8)
    table_a = BlockTable("a", 4, allocator)
    table_b = BlockTable("b", 4, allocator)
    table_a.append_slots(2)
    table_b.append_slots(6)
    tables = torch.stack([table_a.block_table_tensor(2), table_b.block_table_tensor(2)])
    view = cache.read(0, torch.tensor([2, 6]), tables)
    assert view.max_len == 6
    assert view.padded is True
    assert view.k.shape[0] == 2


def test_uniform_length_is_not_padded() -> None:
    cache = _contiguous()
    view = cache.read(0, torch.tensor([4, 4]))
    assert view.max_len == 4
    assert view.padded is False


def test_contiguous_read_is_a_view_not_a_copy() -> None:
    cache = _contiguous()
    view = cache.read(0, torch.tensor([4]))
    assert view.k.data_ptr() == cache.storage.data_ptr()


def test_write_validation_errors() -> None:
    cache = _paged()
    slots = torch.arange(3, dtype=torch.long)
    with pytest.raises(ValueError, match="key shape"):
        cache.write(0, torch.randn(2, 2, 4), torch.randn(3, 2, 4), slots)
    with pytest.raises(ValueError, match="slot_mapping has"):
        cache.write(0, torch.randn(3, 2, 4), torch.randn(3, 2, 4), torch.arange(2))
    with pytest.raises(TypeError, match="torch.long"):
        cache.write(0, torch.randn(3, 2, 4), torch.randn(3, 2, 4), slots.float())
    with pytest.raises(IndexError, match="out of bounds"):
        cache.write(0, torch.randn(2, 2, 4), torch.randn(2, 2, 4), torch.tensor([0, 999]))
    with pytest.raises(IndexError, match="layer_idx"):
        cache.write(5, torch.randn(1, 2, 4), torch.randn(1, 2, 4), torch.zeros(1, dtype=torch.long))


def test_empty_write_is_allowed() -> None:
    cache = _paged()
    cache.write(0, torch.empty(0, 2, 4), torch.empty(0, 2, 4), torch.empty(0, dtype=torch.long))


def test_paged_read_requires_block_tables() -> None:
    cache = _paged()
    with pytest.raises(ValueError, match="block_tables"):
        cache.read(0, torch.tensor([4]))


def test_read_rejects_seq_lens_beyond_capacity() -> None:
    cache = _contiguous(max_seq_len=8)
    with pytest.raises(ValueError, match="exceeds capacity"):
        cache.read(0, torch.tensor([9]))


def test_block_table_ids_are_range_checked() -> None:
    cache = _paged(num_blocks=4)
    tables = torch.tensor([[0, 9]], dtype=torch.long)
    with pytest.raises(IndexError, match="block table ids out of range"):
        cache.read(0, torch.tensor([5]), tables)


def test_reset_zeroes_storage() -> None:
    cache = _paged()
    allocator = BlockAllocator(8)
    table = BlockTable("a", 4, allocator)
    slots = table.append_slots(4)
    ones = torch.ones(4, cache.num_kv_heads, cache.head_dim)
    cache.write(0, ones, ones, slots)
    cache.reset()
    assert torch.all(cache.storage == 0)


def test_backend_mismatch_rejected() -> None:
    model = _model_config()
    contiguous_config = CacheConfig(
        block_size=4,
        num_blocks=8,
        dtype=torch.float32,
        backend="contiguous",
        max_num_seqs=1,
        max_seq_len=8,
    )
    with pytest.raises(ValueError, match="backend='paged'"):
        PagedKVCache(contiguous_config, model)

    paged_config = CacheConfig(block_size=4, num_blocks=8, dtype=torch.float32, backend="paged")
    with pytest.raises(ValueError, match="backend='contiguous'"):
        ContiguousKVCache(paged_config, model)
