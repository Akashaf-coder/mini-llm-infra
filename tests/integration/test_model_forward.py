"""Model-level correctness: shapes, causality, determinism, prefix consistency.

These are the week-1 exit criteria, expressed as tests.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.config import ModelConfig
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.utils.seed import set_seed


def test_logits_shape_and_vocab(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    ids = torch.tensor([[1, 2, 3, 4]])
    positions = torch.arange(4).unsqueeze(0)
    logits = tiny_model.forward(ids, positions)
    assert logits.shape == (1, 4, tiny_config.vocab_size)
    assert torch.isfinite(logits).all()


def test_changing_future_tokens_does_not_change_past_logits(tiny_model: CausalLMModel) -> None:
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    positions = torch.arange(5).unsqueeze(0)
    baseline = tiny_model.forward(ids, positions)
    modified = ids.clone()
    modified[0, 4] = 6
    changed = tiny_model.forward(modified, positions)
    assert torch.allclose(baseline[:, :4], changed[:, :4], atol=1e-6)
    assert not torch.allclose(baseline[:, 4], changed[:, 4], atol=1e-4)


def test_full_forward_matches_prefix_recompute(tiny_model: CausalLMModel) -> None:
    """Week-1 exit criterion: position t of a full forward == last token of prefix t+1."""
    ids = torch.tensor([[3, 9, 4, 1, 5]])
    full = tiny_model.forward(ids, torch.arange(5).unsqueeze(0))[0]
    for position in range(5):
        prefix = ids[:, : position + 1]
        recomputed = tiny_model.forward(prefix, torch.arange(position + 1).unsqueeze(0))[0, -1]
        assert torch.allclose(full[position], recomputed, rtol=1e-5, atol=1e-6), (
            f"divergence at position {position}"
        )


def test_batch_rows_are_independent(tiny_model: CausalLMModel) -> None:
    single = torch.tensor([[7, 8, 9]])
    batched = torch.tensor([[7, 8, 9], [7, 8, 9]])
    positions = torch.arange(3).unsqueeze(0).expand(2, 3)
    single_logits = tiny_model.forward(single, positions[:1])
    batched_logits = tiny_model.forward(batched, positions)
    assert torch.allclose(single_logits[0], batched_logits[0], atol=1e-6)
    assert torch.allclose(single_logits[0], batched_logits[1], atol=1e-6)


def test_initialisation_is_seed_deterministic(tiny_config: ModelConfig) -> None:
    set_seed(7)
    first = CausalLMModel(tiny_config)
    set_seed(7)
    second = CausalLMModel(tiny_config)
    ids = torch.tensor([[1, 2, 3]])
    positions = torch.arange(3).unsqueeze(0)
    assert torch.equal(first.forward(ids, positions), second.forward(ids, positions))


def test_different_seeds_produce_different_weights(tiny_config: ModelConfig) -> None:
    set_seed(1)
    first = CausalLMModel(tiny_config)
    set_seed(2)
    second = CausalLMModel(tiny_config)
    assert not torch.allclose(first.embed_tokens.weight, second.embed_tokens.weight)


def test_gqa_and_mha_models_run(mha_model: CausalLMModel) -> None:
    ids = torch.tensor([[1, 2]])
    logits = mha_model.forward(ids, torch.arange(2).unsqueeze(0))
    assert logits.shape == (1, 2, mha_model.config.vocab_size)


def test_logit_indices_return_only_selected_rows(tiny_model: CausalLMModel) -> None:
    ids = torch.tensor([[1, 2, 3, 4]])
    positions = torch.arange(4).unsqueeze(0)
    full = tiny_model.forward(ids, positions)
    selected = tiny_model.forward(ids, positions, logit_indices=torch.tensor([3]))
    assert selected.shape == (1, tiny_model.config.vocab_size)
    assert torch.allclose(selected[0], full[0, 3], atol=1e-6)


def test_invalid_inputs_are_rejected(tiny_model: CausalLMModel) -> None:
    with pytest.raises(ValueError, match="input_ids must be"):
        tiny_model.forward(torch.tensor([1, 2, 3]), torch.arange(3))
    with pytest.raises(ValueError, match="differ"):
        tiny_model.forward(torch.tensor([[1, 2]]), torch.arange(3).unsqueeze(0))
    with pytest.raises(TypeError, match="torch.long"):
        tiny_model.forward(torch.tensor([[1.0, 2.0]]), torch.arange(2).unsqueeze(0))
    with pytest.raises(ValueError, match="out of range"):
        tiny_model.forward(torch.tensor([[tiny_model.config.vocab_size]]), torch.arange(1).unsqueeze(0))
    with pytest.raises(ValueError, match="empty sequence"):
        tiny_model.forward(torch.empty(1, 0, dtype=torch.long), torch.empty(1, 0, dtype=torch.long))


def test_tied_embeddings_share_weights(mha_config: ModelConfig) -> None:
    model = CausalLMModel(mha_config)
    assert model.lm_head.weight.data_ptr() == model.embed_tokens.weight.data_ptr()


def test_method_describe_reports_architecture(tiny_model: CausalLMModel) -> None:
    info = tiny_model.describe()
    assert info["attention_backend"] == "eager"
    assert info["num_parameters"] == tiny_model.config.num_parameters()
    assert info["num_kv_heads"] == 2


def test_tiny_generation_is_deterministic(tiny_model: CausalLMModel) -> None:
    from mini_llm_infra.generation import generate_greedy_no_cache

    prompt = [3, 1, 4, 1, 5]
    first = generate_greedy_no_cache(tiny_model, prompt, 5)
    second = generate_greedy_no_cache(tiny_model, prompt, 5)
    assert first.token_ids == second.token_ids
    assert len(first.token_ids) == 5


def test_batched_no_cache_matches_single_prompt_greedy(tiny_model: CausalLMModel) -> None:
    from mini_llm_infra.generation import (
        generate_greedy_batch_no_cache,
        generate_greedy_no_cache,
    )

    prompts = [[3, 1, 4, 1, 5], [2, 7, 1], [9, 2, 6, 5, 3, 5]]
    expected = [generate_greedy_no_cache(tiny_model, prompt, 4).token_ids for prompt in prompts]
    result = generate_greedy_batch_no_cache(tiny_model, prompts, 4)
    assert result.token_ids == expected
    assert result.steps == 4
    assert result.num_forward_tokens == sum(
        sum(len(prompt) + step for prompt in prompts) for step in range(4)
    )


def test_fused_add_rmsnorm_flag_cpu_matches_default(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    from mini_llm_infra.config import ModelConfig as _ModelConfig

    assert isinstance(tiny_config, _ModelConfig)
    fused_config = tiny_config.replace(fused_add_rmsnorm=True)
    fused_model = CausalLMModel(fused_config, attention_backend="eager", device="cpu", dtype=torch.float32)
    fused_model.load_state_dict(tiny_model.state_dict())
    ids = torch.tensor([[3, 1, 4, 1, 5, 9], [2, 7, 1, 8, 2, 8]])
    positions = torch.arange(6).unsqueeze(0).expand(2, 6)
    assert torch.allclose(tiny_model.forward(ids, positions), fused_model.forward(ids, positions), atol=1e-6)
