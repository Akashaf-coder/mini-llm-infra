# Roadmap (explicitly out of scope for v1)

Everything here is *intentionally* unimplemented. The list exists so that future
work is a decision, not an accident.

## Inference features

| Feature | Why it is excluded now | What it needs |
|---|---|---|
| Chunked prefill | one long prompt can block a token budget | budget split + partial-prefix metadata |
| Batched uncached baseline | KV experiments cover batch 1 for the no-cache path | a padded batched full-prefix loop (`generate_greedy_batch_no_cache`) |
| Prefix cache | sharing complicates block ownership | content hashing, refcounted blocks, COW |
| Preemption / swap | v1 stalls instead of evicting | recompute or swap policy, request re-queue |
| Speculative decoding | needs a draft model and rollback | KV rollback, acceptance accounting |
| Chunked/paged attention kernel | decode direct-block-read kernel implemented as `triton_paged`; prefill still gathers | varlen prefill kernel reading pages directly |
| FlashAttention-style prefill | current Triton path is decode-only | tiled causal kernel with masks |

## Systems features

| Feature | Why it is excluded now | What it needs |
|---|---|---|
| Multi-GPU (TP/PP) | single-node teaching scope | collectives, sharding, all-reduce |
| OpenAI-compatible HTTP API | not part of the acceptance criteria | streaming, auth, rate limits, metrics |
| Quantization (int8/fp8) | orthogonal to the mechanisms being studied | calibration, kernels, accuracy study |
| CUDA graphs | launch overhead is visible in our numbers; the P0 work starts with sync/mask/gather reductions and leaves graphs for the next step | capture/replay + allocator interaction |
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
