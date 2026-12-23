# Roadmap (explicitly out of scope for v1)

Everything here is *intentionally* unimplemented. The list exists so that future
work is a decision, not an accident.

## Implemented after v1 (GPU validated 2026-12-16)

The following were roadmap items and now have opt-in code paths; GPU validation is
now validated on an RTX 4090 D; see docs/experiments/p0-p1-p2-gpu-validation.md:

- chunked prefill (`SchedulerConfig.chunked_prefill`);
- recompute preemption (`SchedulerConfig.enable_preemption`);
- batched no-cache baseline (`generate_greedy_batch_no_cache`, `bench_batch_kv.py`);
- CUDA graph decode for `triton_paged` (`--cuda-graph`, `use_cuda_graph`);
- direct-block paged decode (`triton_paged`, CPU reference tests, GPU parity tests).

## Inference features

| Feature | Why it is excluded now | What it needs |
|---|---|---|
| ~~Chunked prefill~~ | implemented opt-in; GPU validated | `BatchPlan.token_starts` |
| ~~Batched uncached baseline~~ | implemented (`bench_batch_kv.py`); GPU validated | `generate_greedy_batch_no_cache` |
| ~~Prefix cache (full blocks only)~~ | implemented opt-in; GPU benchmark pending | `enable_prefix_cache`, `cache/prefix_cache.py`; no partial-block COW |
| ~~Preemption (recompute only)~~ | implemented opt-in; GPU validated; no swap | `enable_preemption` |
| Speculative decoding | needs a draft model and rollback | KV rollback, acceptance accounting |
| Chunked/paged attention kernel | decode direct-block-read kernel implemented as `triton_paged`; prefill still gathers | varlen prefill kernel reading pages directly |
| FlashAttention-style prefill | current Triton path is decode-only | tiled causal kernel with masks |

## Systems features

| Feature | Why it is excluded now | What it needs |
|---|---|---|
| Multi-GPU (TP/PP) | single-node teaching scope | collectives, sharding, all-reduce |
| OpenAI-compatible HTTP API | not part of the acceptance criteria | streaming, auth, rate limits, metrics |
| Quantization (int8/fp8) | orthogonal to the mechanisms being studied | calibration, kernels, accuracy study |
| ~~CUDA graphs~~ | opt-in `triton_paged` decode graph implemented; not yet measured on GPU | `use_cuda_graph` / `--cuda-graph` |
| Persistent request store | teaching scope | DB, retries, idempotency |

## Measurement work

* Nsight Systems traces on CUDA (`torch.profiler` already produces Chrome traces;
  see `docs/experiments/attention-backends.md` for the profiler snippet).
* Energy per token.
* Multi-tenant fairness under adversarial arrival traces.
* End-to-end comparison against vLLM / SGLang on an identical GPU (v1 only compares
  against Hugging Face).

## Known limitations of the current code

1. **Padding waste**: prefill batches are right-padded, so mixed-length batches do
   redundant work; measured as `padding_waste_tokens`.
2. **Gather cost**: paged reads copy pages into a dense tensor; measured in
   `bench_kv_cache`.
3. **No preemption**: a request that cannot grow its cache stalls for up to
   `max_stalled_steps` steps, then raises. A serving system would preempt instead.
4. **Static batching holds blocks**: finished requests in a static batch keep their
   KV memory until the whole batch finishes (by design, to measure the effect).
5. **Triton prefill falls back to eager**: reported via `prefill_fallbacks`; `triton_paged` is also decode-only.
6. **CPU/MPS numbers are host-overhead dominated** for the tiny model.
