"""Shared fixtures.

Design rules for this suite:

* default tests run on CPU only and never touch the network;
* every test is seeded, so failures are reproducible;
* tiny configs (hidden 32, 2 layers) keep the whole CPU suite in seconds;
* GPU-only tests live in ``tests/gpu`` and are marked ``gpu``.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.utils.seed import set_seed

DEVICE = torch.device("cpu")


@pytest.fixture(autouse=True)
def _deterministic_seed() -> None:
    set_seed(1234)


@pytest.fixture
def tiny_config() -> ModelConfig:
    """GQA tiny model: 4 query heads, 2 KV heads, head_dim 8."""
    return ModelConfig(
        vocab_size=97,
        hidden_size=32,
        num_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )


@pytest.fixture
def mha_config() -> ModelConfig:
    """MHA tiny model: num_kv_heads == num_attention_heads."""
    return ModelConfig(
        vocab_size=61,
        hidden_size=32,
        num_layers=1,
        num_attention_heads=4,
        num_kv_heads=4,
        head_dim=8,
        intermediate_size=32,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )


@pytest.fixture
def tiny_model(tiny_config: ModelConfig) -> CausalLMModel:
    return CausalLMModel(tiny_config, attention_backend="eager", device=DEVICE)


@pytest.fixture
def mha_model(mha_config: ModelConfig) -> CausalLMModel:
    return CausalLMModel(mha_config, attention_backend="eager", device=DEVICE)


@pytest.fixture
def tiny_cache_config() -> CacheConfig:
    """64 token slots, block size 8, enough for 2 sequences of 32 tokens."""
    return CacheConfig(
        block_size=8,
        num_blocks=8,
        dtype=torch.float32,
        backend="paged",
        device="cpu",
        max_num_seqs=2,
        max_seq_len=32,
    )


@pytest.fixture
def scheduler_config() -> SchedulerConfig:
    return SchedulerConfig(max_num_seqs=4, max_num_batched_tokens=64)
