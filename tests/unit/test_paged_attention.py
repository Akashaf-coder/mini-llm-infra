"""Paged decode attention: block-table addressing and online softmax (CPU).

The Triton paged kernel cannot run on macOS; these tests exercise the same
block-table walk and online-softmax update in the CPU reference and compare it
with the eager kernel on a dense gather of the identical cache contents.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache.allocator import BlockAllocator
from mini_llm_infra.cache.block_table import BlockTable
from mini_llm_infra.cache.paged import PagedKVCache
from mini_llm_infra.config import CacheConfig, ModelConfig
from mini_llm_infra.kernels.eager_attention import EagerAttentionBackend
from mini_llm_infra.kernels.reference_paged_attention import paged_decode_reference
from mini_llm_infra.model.metadata import AttentionMetadata


def _setup(
    *,
    block_size: int = 5,
    head_dim: int = 12,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    num_layers: int = 1,
    num_blocks: int = 24,
    blocks_a: int = 3,
    blocks_b: int = 3,
):
    config = ModelConfig(
        vocab_size=32,
        hidden_size=num_heads * head_dim,
        num_layers=num_layers,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    cache_config = CacheConfig(
        block_size=block_size,
        num_blocks=num_blocks,
        dtype=torch.float32,
        backend="paged",
        device="cpu",
    )
    cache = PagedKVCache(cache_config, config)
    allocator = BlockAllocator(num_blocks)

    # Interleave the requests' physical blocks so non-contiguous tables are tested.
    table_a = BlockTable("a", block_size, allocator)
    table_a.append_slots(2 * block_size)  # blocks 0, 1
    decoy = BlockTable("decoy", block_size, allocator)
    decoy.append_slots(block_size)  # block 2
    table_a.append_slots(block_size)  # block 3 -> [0, 1, 3]
    if blocks_a > 3:
        table_a.append_slots((blocks_a - 3) * block_size)
    table_b = BlockTable("b", block_size, allocator)
    table_b.append_slots(block_size)  # block 4
    if blocks_b > 3:
        table_b.append_slots((blocks_b - 3) * block_size)
    table_b.append_slots(2 * block_size)  # blocks 5, 6 -> [4, 5, 6]
    return cache, config, table_a, table_b


def _write_tokens(cache: PagedKVCache, table: BlockTable, count: int, generator: torch.Generator) -> None:
    keys = torch.randn(count, cache.num_kv_heads, cache.head_dim, generator=generator)
    values = torch.randn(count, cache.num_kv_heads, cache.head_dim, generator=generator)
    cache.write(0, keys, values, table.slots_for(0, count))


def test_reference_matches_eager_for_non_contiguous_blocks() -> None:
    cache, _config, table_a, table_b = _setup()
    generator = torch.Generator().manual_seed(0)
    seq_a, seq_b = 2 * 5 + 3, 3 * 5  # 13 and 15 tokens -> blocks [0,1,3] and [4,5,6]
    _write_tokens(cache, table_a, seq_a, generator)
    _write_tokens(cache, table_b, seq_b, generator)

    block_tables = torch.stack([table_a.block_table_tensor(3), table_b.block_table_tensor(3)])
    kv_lens = torch.tensor([seq_a, seq_b], dtype=torch.long)
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(2, dtype=torch.long),
        kv_lens=kv_lens,
        slot_mapping=torch.zeros(2, dtype=torch.long),
        token_indices=torch.arange(2, dtype=torch.long),
        block_tables=block_tables,
        needs_token_select=False,
    )
    q = torch.randn(2, 4, 1, 12, generator=generator)
    scale = 12**-0.5

    actual = paged_decode_reference(q, cache, metadata, layer_idx=0, scale=scale)
    dense = cache.read(0, kv_lens, block_tables)
    expected = EagerAttentionBackend().forward(q, dense.k, dense.v, metadata=metadata, scale=scale)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    ("block_size", "seq_lens"),
    [
        (4, [7, 16]),
        (8, [1, 33]),
        (3, [5, 10]),
        (16, [16, 17]),
    ],
)
def test_ragged_lengths_and_partial_blocks(block_size: int, seq_lens: list[int]) -> None:
    generator = torch.Generator().manual_seed(1)
    seq_a, seq_b = seq_lens
    blocks_b = (seq_b + block_size - 1) // block_size
    cache, _config, table_a, table_b = _setup(block_size=block_size, num_blocks=32, blocks_b=max(3, blocks_b))
    _write_tokens(cache, table_a, seq_a, generator)
    _write_tokens(cache, table_b, seq_b, generator)
    max_blocks = max(
        (seq_a + block_size - 1) // block_size,
        (seq_b + block_size - 1) // block_size,
        table_a.num_blocks,
        table_b.num_blocks,
    )
    block_tables = torch.stack(
        [table_a.block_table_tensor(max_blocks), table_b.block_table_tensor(max_blocks)]
    )
    kv_lens = torch.tensor(seq_lens, dtype=torch.long)
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(2, dtype=torch.long),
        kv_lens=kv_lens,
        slot_mapping=torch.zeros(2, dtype=torch.long),
        token_indices=torch.arange(2, dtype=torch.long),
        block_tables=block_tables,
    )
    q = torch.randn(2, 4, 1, 12, generator=generator)
    scale = 12**-0.5
    actual = paged_decode_reference(q, cache, metadata, scale=scale)
    dense = cache.read(0, kv_lens, block_tables)
    expected = EagerAttentionBackend().forward(q, dense.k, dense.v, metadata=metadata, scale=scale)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_gqa_heads_share_kv_without_repeat_copy() -> None:
    cache, _config, table_a, _table_b = _setup(
        block_size=4, head_dim=16, num_heads=8, num_kv_heads=2, num_blocks=16
    )
    generator = torch.Generator().manual_seed(2)
    seq = 9
    _write_tokens(cache, table_a, seq, generator)
    block_tables = table_a.block_table_tensor(3).unsqueeze(0)
    kv_lens = torch.tensor([seq], dtype=torch.long)
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(1, dtype=torch.long),
        kv_lens=kv_lens,
        slot_mapping=torch.zeros(1, dtype=torch.long),
        token_indices=torch.arange(1, dtype=torch.long),
        block_tables=block_tables,
    )
    q = torch.randn(1, 8, 1, 16, generator=generator)
    actual = paged_decode_reference(q, cache, metadata, scale=16**-0.5)
    dense = cache.read(0, kv_lens, block_tables)
    expected = EagerAttentionBackend().forward(q, dense.k, dense.v, metadata=metadata, scale=16**-0.5)
    assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)


def test_requires_block_tables_and_decode_shape() -> None:
    cache, _config, table_a, _table_b = _setup()
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(1, dtype=torch.long),
        kv_lens=torch.tensor([3], dtype=torch.long),
        slot_mapping=torch.zeros(1, dtype=torch.long),
        token_indices=torch.arange(1, dtype=torch.long),
        block_tables=None,
    )
    with pytest.raises(ValueError, match="block_tables"):
        paged_decode_reference(torch.randn(1, 4, 1, 12), cache, metadata)
    metadata.block_tables = table_a.block_table_tensor(3).unsqueeze(0)
    with pytest.raises(ValueError, match="q_len=1"):
        paged_decode_reference(torch.randn(1, 4, 3, 12), cache, metadata)


def test_metadata_prepare_rejects_out_of_range_block_table() -> None:
    cache, _config, table_a, _table_b = _setup()
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(1, dtype=torch.long),
        kv_lens=torch.tensor([3], dtype=torch.long),
        slot_mapping=torch.zeros(1, dtype=torch.long),
        token_indices=torch.arange(1, dtype=torch.long),
        block_tables=torch.tensor([[999]], dtype=torch.long),
    )
    with pytest.raises(IndexError, match="block table ids out of range"):
        metadata.prepare(1, cache=cache)


def test_triton_paged_backend_requires_cuda() -> None:
    if torch.cuda.is_available():
        pytest.skip("CUDA is available; the guard path is not reachable here")
    from mini_llm_infra.kernels import build_attention_backend

    with pytest.raises(RuntimeError, match="triton_paged"):
        build_attention_backend("triton_paged")
