"""Configuration validation: fail early, fail with context."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from mini_llm_infra.config import (
    CacheConfig,
    ModelConfig,
    SchedulerConfig,
    dtype_from_str,
    dtype_to_str,
)
from mini_llm_infra.model.transformer import CausalLMModel


def _valid_kwargs(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_layers": 2,
        "num_attention_heads": 4,
        "num_kv_heads": 2,
        "head_dim": 8,
        "intermediate_size": 64,
        "max_position_embeddings": 128,
    }
    base.update(overrides)
    return base


def test_valid_config_derives_geometry() -> None:
    config = ModelConfig(**_valid_kwargs())  # type: ignore[arg-type]
    assert config.num_kv_groups == 2
    assert config.attention_scale == pytest.approx(8**-0.5)


def test_hidden_size_must_match_heads_times_head_dim() -> None:
    with pytest.raises(ValueError, match="hidden_size"):
        ModelConfig(**_valid_kwargs(hidden_size=48))  # type: ignore[arg-type]


def test_kv_heads_must_divide_query_heads() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(**_valid_kwargs(num_kv_heads=3))  # type: ignore[arg-type]


def test_kv_heads_cannot_exceed_query_heads() -> None:
    with pytest.raises(ValueError, match="divisible|<= num_attention_heads"):
        ModelConfig(**_valid_kwargs(num_kv_heads=8))  # type: ignore[arg-type]


@pytest.mark.parametrize("field", ["vocab_size", "num_layers", "intermediate_size"])
def test_positive_integers_enforced(field: str) -> None:
    with pytest.raises(ValueError, match=field):
        ModelConfig(**_valid_kwargs(**{field: 0}))  # type: ignore[arg-type]


def test_bool_is_not_an_int_for_shapes() -> None:
    with pytest.raises(TypeError):
        ModelConfig(**_valid_kwargs(num_layers=True))  # type: ignore[arg-type]


def test_config_is_frozen() -> None:
    config = ModelConfig(**_valid_kwargs())  # type: ignore[arg-type]
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.hidden_size = 64  # type: ignore[misc]


def test_num_parameters_matches_module_count() -> None:
    config = ModelConfig(**_valid_kwargs())  # type: ignore[arg-type]
    model = CausalLMModel(config)
    assert config.num_parameters() == model.num_parameters()


def test_num_parameters_tied_embeddings_counted_once() -> None:
    tied = ModelConfig(**_valid_kwargs(tie_word_embeddings=True))  # type: ignore[arg-type]
    untied = ModelConfig(**_valid_kwargs(tie_word_embeddings=False))  # type: ignore[arg-type]
    assert untied.num_parameters() - tied.num_parameters() == tied.vocab_size * tied.hidden_size
    assert CausalLMModel(tied).num_parameters() == tied.num_parameters()


def test_cache_bytes_formula() -> None:
    config = ModelConfig(**_valid_kwargs())  # type: ignore[arg-type]
    tokens = 17
    expected = 2 * config.num_layers * tokens * config.num_kv_heads * config.head_dim * 4
    assert config.cache_bytes(tokens, torch.float32) == expected
    assert config.cache_bytes(tokens, torch.float16) == expected // 2


def test_model_config_roundtrip_and_unknown_fields() -> None:
    config = ModelConfig(**_valid_kwargs())  # type: ignore[arg-type]
    assert ModelConfig.from_dict(config.to_dict()) == config
    with pytest.raises(ValueError, match="unknown"):
        ModelConfig.from_dict({**config.to_dict(), "nope": 1})


def test_cache_config_defaults_and_capacity() -> None:
    config = CacheConfig(block_size=16, num_blocks=4, dtype=torch.float32, backend="paged")
    assert config.capacity_tokens == 64
    assert config.max_seq_len == 64  # a single request may use the whole pool


def test_cache_config_rejects_float16_cpu() -> None:
    with pytest.raises(ValueError, match="float16"):
        CacheConfig(block_size=16, num_blocks=4, dtype=torch.float16, backend="paged", device="cpu")


def test_cache_config_allows_float16_cuda() -> None:
    config = CacheConfig(block_size=16, num_blocks=4, dtype=torch.float16, backend="paged", device="cuda")
    assert config.dtype == torch.float16


@pytest.mark.parametrize("field", ["block_size", "num_blocks", "max_num_seqs"])
def test_cache_config_positive_fields(field: str) -> None:
    kwargs = {"block_size": 8, "num_blocks": 8, "dtype": torch.float32, field: 0}
    with pytest.raises(ValueError, match=field):
        CacheConfig(**kwargs)  # type: ignore[arg-type]


def test_cache_config_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="backend"):
        CacheConfig(block_size=8, num_blocks=8, dtype=torch.float32, backend="magic")  # type: ignore[arg-type]


def test_contiguous_requires_max_seq_len() -> None:
    with pytest.raises(ValueError, match="max_seq_len"):
        CacheConfig(block_size=8, num_blocks=8, dtype=torch.float32, backend="contiguous")


def test_contiguous_requires_enough_slots() -> None:
    with pytest.raises(ValueError, match="contiguous cache needs"):
        CacheConfig(
            block_size=8,
            num_blocks=2,
            dtype=torch.float32,
            backend="contiguous",
            max_num_seqs=2,
            max_seq_len=32,
        )


def test_cache_config_roundtrip_uses_dtype_strings() -> None:
    config = CacheConfig(block_size=8, num_blocks=8, dtype=torch.bfloat16, backend="paged", device="cpu")
    data = config.to_dict()
    assert data["dtype"] == "bfloat16"
    assert CacheConfig.from_dict(data) == config


def test_dtype_helpers() -> None:
    assert dtype_from_str("float32") is torch.float32
    assert dtype_from_str(torch.float16) is torch.float16
    assert dtype_to_str(torch.bfloat16) == "bfloat16"
    with pytest.raises(ValueError, match="unknown dtype"):
        dtype_from_str("int8")


def test_scheduler_config_validation() -> None:
    config = SchedulerConfig(max_num_seqs=2, max_num_batched_tokens=16)
    assert SchedulerConfig.from_dict(config.to_dict()) == config
    with pytest.raises(ValueError, match="max_num_seqs"):
        SchedulerConfig(max_num_seqs=0, max_num_batched_tokens=16)
    with pytest.raises(ValueError, match="policy"):
        SchedulerConfig(max_num_seqs=1, max_num_batched_tokens=16, policy="sjf")  # type: ignore[arg-type]
