# Experiment: Qwen2-0.5B parity with Hugging Face

**Date**: 2026-11-11
**Host**: Apple M5, 24 GB, macOS 27.0.1, CPU only, PyTorch 2.15.0, transformers 5.22.2
**Checkpoint**: `Qwen/Qwen2-0.5B` (fp32, 494,032,768 parameters)
**Command**: `uv run python -m pytest tests/parity/test_hf_qwen2.py -q` → **9 passed in 35 s**

## Question

Can the engine load a real checkpoint without unexplained missing/unexpected keys,
and reproduce the reference implementation's logits and greedy tokens?

## Model geometry recovered by the adapter

| Field | Value | Note |
|---|---|---|
| hidden_size | 896 | = 14 heads × 64 |
| layers | 24 | |
| attention | 14 query heads / **2 KV heads** | GQA with group size 7 |
| intermediate_size | 4864 | SwiGLU |
| rope_theta | **1 000 000** | stored in `rope_scaling`, *not* as a top-level attribute |
| tie_word_embeddings | true | `lm_head.weight` aliases `embed_tokens.weight` |
| attention_bias | true (q/k/v), o_proj none | |
| mlp_bias | false | |

## Result

| Check | Result |
|---|---|
| weight load (missing / unexpected / shape mismatch) | 0 / 0 / 0 |
| max abs logit difference vs HF, 3 prompts, fp32 | **0.0** (bit-exact) |
| cached pipeline vs single full forward (real model) | identical (`atol=1e-4`) |
| greedy tokens vs `model.generate`, 16 steps, 2 prompts | identical |
| decoded text | identical |

The engine's fp32 CPU path reproduces Hugging Face exactly for this model. No
tolerance widening was needed.

## A bug worth documenting

The first adapter version read the RoPE base frequency as
`getattr(hf_config, "rope_theta", 10000.0)`. In transformers 5 the field moved to
`rope_scaling = {"rope_theta": 1e6, "rope_type": "default"}`, so the adapter silently
used **10 000 instead of 1 000 000**.

Effect:

* `argmax` still produced the correct next token (`"Paris"`), i.e. a smoke test would
  have passed;
* max abs logit difference was **0.99** on a logit scale of ~18, and the error grows
  with sequence position.

That is exactly the failure mode the spec warns about: a plausible output hiding a
wrong computation. It is now pinned by two tests:

* `test_config_translation_matches_hf` asserts `rope_theta == 1e6`;
* `test_logits_match_huggingface` asserts `< 1e-4` per prompt.

## Limitations

* Single checkpoint family (Qwen2); no second architecture was adapted.
* CPU fp32 only; fp16/BF16 parity on CUDA is exercised by the GPU test suite, not by
  this experiment.
* 16 generated tokens: parity over longer horizons is expected but not measured here.
