"""Week-7 parity: our engine vs Hugging Face on the real Qwen2-0.5B weights.

Requires the checkpoint at ``models/Qwen2-0.5B`` (see ``scripts/download_model.py``).
Skipped automatically when it is absent, so the CPU suite stays self-contained.

Three levels are checked, strongest first:

1. **Logits**: identical to ``1e-4`` in float32 (in practice bit-exact).
2. **Cached pipeline**: per-position logits of prefill+decode match a single full
   forward on the real model (our own cache parity, now with 24 layers and GQA).
3. **Greedy tokens**: identical token sequence over 16 steps, with the first
   divergence position and logit gap reported if it ever happens.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mini_llm_infra.cache import build_kv_cache
from mini_llm_infra.config import CacheConfig, SchedulerConfig
from mini_llm_infra.engine import InferenceEngine
from mini_llm_infra.generation import cached_step_logits
from mini_llm_infra.model.adapters.qwen2 import load_checkpoint
from mini_llm_infra.request import GenerateRequest, SamplingParams

MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / "Qwen2-0.5B"
pytestmark = [
    pytest.mark.skipif(not MODEL_DIR.exists(), reason=f"checkpoint not found at {MODEL_DIR}"),
    pytest.mark.slow,
]

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    return",
    "In a distant galaxy, the last library",
]


@pytest.fixture(scope="module")
def loaded():
    """Load our model and the HF reference once per module."""
    from transformers import AutoModelForCausalLM  # noqa: PLC0415

    model, adapter, tokenizer = load_checkpoint(str(MODEL_DIR), device="cpu", dtype=torch.float32)
    reference = AutoModelForCausalLM.from_pretrained(
        str(MODEL_DIR), dtype=torch.float32, attn_implementation="eager"
    )
    reference.eval()
    return model, adapter, tokenizer, reference


def test_config_translation_matches_hf(loaded) -> None:
    model, adapter, _, reference = loaded
    hf = reference.config
    config = model.config
    assert config.vocab_size == hf.vocab_size
    assert config.hidden_size == hf.hidden_size
    assert config.num_layers == hf.num_hidden_layers
    assert config.num_attention_heads == hf.num_attention_heads
    assert config.num_kv_heads == hf.num_key_value_heads
    assert config.intermediate_size == hf.intermediate_size
    assert config.tie_word_embeddings == hf.tie_word_embeddings
    # Qwen2-0.5B ships rope_theta inside rope_scaling; the adapter must find it.
    assert config.rope_theta == pytest.approx(1_000_000.0)
    assert config.num_kv_groups > 1  # GQA is actually exercised


def test_weights_are_complete(loaded) -> None:
    """Every engine tensor has a checkpoint source, and nothing is left uninitialised."""
    model, adapter, _, _ = loaded
    state = adapter.to_hf_state_dict(model)
    report = adapter.load_weights(model, state)
    assert report.ok, report.summary()
    assert not report.missing and not report.unexpected and not report.shape_mismatch
    assert model.config.num_parameters() == model.num_parameters()


def test_load_report_flags_missing_and_unexpected(loaded) -> None:
    model, adapter, _, _ = loaded
    state = adapter.to_hf_state_dict(model)
    broken = {key: value for key, value in state.items() if "layers.0.self_attn.q_proj.weight" not in key}
    broken["model.layers.0.not_a_real.weight"] = torch.zeros(1)
    report = adapter.load_weights(model, broken, verify=False)
    assert report.missing, "dropping a real tensor must be reported as missing"
    assert report.unexpected == ["model.layers.0.not_a_real.weight"]
    with pytest.raises(RuntimeError, match="weight load failed"):
        adapter.load_weights(model, broken, verify=True)
    # Restore correct weights for the remaining tests.
    adapter.load_weights(model, state)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_logits_match_huggingface(loaded, prompt: str) -> None:
    model, _, tokenizer, reference = loaded
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    with torch.inference_mode():
        ours = model.forward(torch.tensor([ids]), torch.arange(len(ids)).unsqueeze(0))[0]
        theirs = reference(input_ids=torch.tensor([ids])).logits[0]
    gap = (ours - theirs).abs().max().item()
    assert gap < 1e-4, f"max |Δlogit| = {gap:.6f} for prompt {prompt!r}"


def test_cached_pipeline_matches_full_forward(loaded) -> None:
    model, _, tokenizer, _ = loaded
    ids = tokenizer.encode(PROMPTS[0], add_special_tokens=False) + [12095, 13, 576, 6722]
    cache_config = CacheConfig(
        block_size=16, num_blocks=64, dtype=torch.float32, backend="paged", device="cpu"
    )
    cache = build_kv_cache(cache_config, model.config)
    rows = cached_step_logits(model, cache, ids, prompt_len=len(tokenizer.encode(PROMPTS[0])))
    reference = model.forward(torch.tensor([ids]), torch.arange(len(ids)).unsqueeze(0))[0]
    for position, row in enumerate(rows):
        assert torch.allclose(row, reference[position], rtol=1e-5, atol=1e-4), (
            f"cached logits diverge at position {position}"
        )


@pytest.mark.parametrize("prompt", PROMPTS[:2])
def test_greedy_tokens_match_huggingface(loaded, prompt: str) -> None:
    model, _, tokenizer, reference = loaded
    max_new_tokens = 16
    ids = tokenizer.encode(prompt, add_special_tokens=False)

    with torch.inference_mode():
        hf_tokens = reference.generate(
            input_ids=torch.tensor([ids]),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )[0, len(ids) :].tolist()

    cache_config = CacheConfig(
        block_size=16, num_blocks=64, dtype=torch.float32, backend="paged", device="cpu"
    )
    scheduler_config = SchedulerConfig(max_num_seqs=2, max_num_batched_tokens=256)
    engine = InferenceEngine.from_config(model.config, cache_config, scheduler_config, model=model)
    output = engine.generate(
        [
            GenerateRequest(
                prompt=ids,
                sampling_params=SamplingParams(max_new_tokens=max_new_tokens),
            )
        ]
    )[0]

    ours = output.output_token_ids
    divergence = next(
        (index for index, (left, right) in enumerate(zip(ours, hf_tokens, strict=False)) if left != right),
        None,
    )
    assert divergence is None, (
        f"tokens diverge at step {divergence}: ours={ours[max(0, divergence - 2) : divergence + 3]} "
        f"hf={hf_tokens[max(0, divergence - 2) : divergence + 3]}"
    )
    assert tokenizer.decode(ours) == tokenizer.decode(hf_tokens)
