"""CUDA-only: fused Triton paged decode kernel against the eager reference.

Skipped without a CUDA device (and without Triton).  Exercises non-contiguous
physical blocks, ragged sequence lengths, GQA heads and a partial final block.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache.allocator import BlockAllocator
from mini_llm_infra.cache.block_table import BlockTable
from mini_llm_infra.cache.paged import PagedKVCache
from mini_llm_infra.config import CacheConfig, ModelConfig
from mini_llm_infra.kernels import build_attention_backend
from mini_llm_infra.kernels.eager_attention import EagerAttentionBackend
from mini_llm_infra.model.metadata import AttentionMetadata

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
]


def _config(heads: int = 4, kv_heads: int = 2, head_dim: int = 64) -> ModelConfig:
    return ModelConfig(
        vocab_size=32,
        hidden_size=heads * head_dim,
        num_layers=1,
        num_attention_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        intermediate_size=32,
        max_position_embeddings=64,
    )


def _cache_and_tables(block_size: int):
    config = _config()
    cache = PagedKVCache(
        CacheConfig(
            block_size=block_size,
            num_blocks=32,
            dtype=torch.float16,
            backend="paged",
            device="cuda",
        ),
        config,
    )
    allocator = BlockAllocator(32)
    table_a = BlockTable("a", block_size, allocator)
    table_a.append_slots(2 * block_size)  # blocks 0,1
    decoy = BlockTable("decoy", block_size, allocator)
    decoy.append_slots(block_size)  # block 2
    table_a.append_slots(block_size)  # block 3 -> [0,1,3]
    table_b = BlockTable("b", block_size, allocator)
    table_b.append_slots(block_size)  # block 4
    table_b.append_slots(2 * block_size)  # blocks 5,6 -> [4,5,6]
    return config, cache, table_a, table_b


def test_triton_paged_matches_eager_on_non_contiguous_blocks() -> None:
    try:
        backend = build_attention_backend("triton_paged")
    except RuntimeError as exc:
        pytest.skip(f"triton unavailable: {exc}")
    block_size = 16
    config, cache, table_a, table_b = _cache_and_tables(block_size)
    generator = torch.Generator(device="cuda").manual_seed(0)

    seq_a, seq_b = 2 * block_size + 5, 3 * block_size  # 37 and 48 -> blocks [0,1,3], [4,5,6]
    keys_a = torch.randn(
        seq_a, config.num_kv_heads, config.head_dim, generator=generator, device="cuda", dtype=torch.float16
    )
    values_a = torch.randn_like(keys_a)
    keys_b = torch.randn(
        seq_b, config.num_kv_heads, config.head_dim, generator=generator, device="cuda", dtype=torch.float16
    )
    values_b = torch.randn_like(keys_b)
    cache.write(0, keys_a, values_a, table_a.slots_for(0, seq_a).to("cuda"))
    cache.write(0, keys_b, values_b, table_b.slots_for(0, seq_b).to("cuda"))

    block_tables = torch.stack([table_a.block_table_tensor(3), table_b.block_table_tensor(3)]).to("cuda")
    kv_lens = torch.tensor([seq_a, seq_b], dtype=torch.long, device="cuda")
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(2, dtype=torch.long, device="cuda"),
        kv_lens=kv_lens,
        slot_mapping=torch.zeros(2, dtype=torch.long, device="cuda"),
        token_indices=torch.arange(2, dtype=torch.long, device="cuda"),
        block_tables=block_tables,
        needs_token_select=False,
    )
    q = torch.randn(
        2,
        config.num_attention_heads,
        1,
        config.head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    scale = config.head_dim**-0.5
    actual = backend.forward_paged(q, cache, metadata=metadata, scale=scale, layer_idx=0)
    dense = cache.read(0, kv_lens, block_tables)
    expected = EagerAttentionBackend().forward(q, dense.k, dense.v, metadata=metadata, scale=scale)
    assert torch.allclose(actual.float(), expected.float(), rtol=1e-2, atol=2e-2)


@pytest.mark.parametrize("seq_len", [1, 5, 32, 33])
def test_triton_paged_tail_block_and_ragged(seq_len: int) -> None:
    try:
        backend = build_attention_backend("triton_paged")
    except RuntimeError as exc:
        pytest.skip(f"triton unavailable: {exc}")
    block_size = 16
    config, cache, table_a, _table_b = _cache_and_tables(block_size)
    generator = torch.Generator(device="cuda").manual_seed(seq_len)
    keys = torch.randn(
        seq_len, config.num_kv_heads, config.head_dim, generator=generator, device="cuda", dtype=torch.float16
    )
    values = torch.randn_like(keys)
    # table_a has 3 blocks = 48 slots; for seq_len=33 the third block is a tail.
    cache.write(0, keys, values, table_a.slots_for(0, seq_len).to("cuda"))
    block_tables = table_a.block_table_tensor(3).unsqueeze(0).to("cuda")
    kv_lens = torch.tensor([seq_len], dtype=torch.long, device="cuda")
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(1, dtype=torch.long, device="cuda"),
        kv_lens=kv_lens,
        slot_mapping=torch.zeros(1, dtype=torch.long, device="cuda"),
        token_indices=torch.arange(1, dtype=torch.long, device="cuda"),
        block_tables=block_tables,
        needs_token_select=False,
    )
    q = torch.randn(
        1,
        config.num_attention_heads,
        1,
        config.head_dim,
        generator=generator,
        device="cuda",
        dtype=torch.float16,
    )
    scale = config.head_dim**-0.5
    actual = backend.forward_paged(q, cache, metadata=metadata, scale=scale, layer_idx=0)
    dense = cache.read(0, kv_lens, block_tables)
    expected = EagerAttentionBackend().forward(q, dense.k, dense.v, metadata=metadata, scale=scale)
    assert torch.allclose(actual.float(), expected.float(), rtol=1e-2, atol=2e-2)


def test_cuda_graph_decode_matches_ungraphed_engine() -> None:
    from mini_llm_infra.config import SchedulerConfig
    from mini_llm_infra.engine import InferenceEngine
    from mini_llm_infra.model.transformer import CausalLMModel
    from mini_llm_infra.request import GenerateRequest, SamplingParams

    try:
        build_attention_backend("triton_paged")
    except RuntimeError as exc:
        pytest.skip(f"triton unavailable: {exc}")
    config = _config()
    model = CausalLMModel(config, attention_backend="triton_paged", device="cuda", dtype=torch.float16)
    cache_config = CacheConfig(
        block_size=16, num_blocks=16, dtype=torch.float16, backend="paged", device="cuda"
    )
    scheduler_config = SchedulerConfig(max_num_seqs=2, max_num_batched_tokens=128)
    requests = [
        GenerateRequest(
            prompt=[1, 2, 3, 4], sampling_params=SamplingParams(max_new_tokens=4), request_id="a"
        ),
        GenerateRequest(prompt=[5, 6, 7], sampling_params=SamplingParams(max_new_tokens=4), request_id="b"),
    ]
    baseline = InferenceEngine.from_config(
        config,
        cache_config,
        scheduler_config,
        model=model,
        attention_backend="triton_paged",
    )
    expected = {out.request_id: out.output_token_ids for out in baseline.generate(requests)}
    graphed = InferenceEngine.from_config(
        config,
        cache_config,
        scheduler_config,
        model=model,
        attention_backend="triton_paged",
        use_cuda_graph=True,
    )
    actual = {out.request_id: out.output_token_ids for out in graphed.generate(requests)}
    assert actual == expected


def test_triton_paged_prefill_fallback_matches_eager() -> None:
    try:
        backend = build_attention_backend("triton_paged")
    except RuntimeError as exc:
        pytest.skip(f"triton unavailable: {exc}")
    config = _config(heads=4, kv_heads=2, head_dim=64)
    generator = torch.Generator(device="cuda").manual_seed(3)
    q = torch.randn(2, 4, 8, 64, generator=generator, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 2, 8, 64, generator=generator, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 2, 8, 64, generator=generator, device="cuda", dtype=torch.float16)
    metadata = AttentionMetadata(
        phase="prefill",
        q_lens=torch.full((2,), 8, dtype=torch.long, device="cuda"),
        kv_lens=torch.full((2,), 8, dtype=torch.long, device="cuda"),
        slot_mapping=torch.zeros(16, dtype=torch.long, device="cuda"),
        token_indices=torch.arange(16, dtype=torch.long, device="cuda"),
        block_tables=None,
    )
    actual = backend.forward(q, k, v, metadata=metadata, scale=config.attention_scale)
    expected = EagerAttentionBackend().forward(q, k, v, metadata=metadata, scale=config.attention_scale)
    assert torch.allclose(actual.float(), expected.float(), rtol=1e-2, atol=2e-2)
