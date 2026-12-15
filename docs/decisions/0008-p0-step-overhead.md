# 0008 — P0: remove per-step host synchronisations and per-layer paged gathers

**Status**: accepted (first P0 iteration, 2026-12-15)

## Context

The RTX 4090 results showed the engine was about 2x slower than Hugging Face on
Qwen2-0.5B serving. The per-step cost was 31.7–35.2 ms for a 24-layer model (~1.3 ms
per layer), while the actual arithmetic of a 0.5B model on a 4090 is a few hundred
microseconds. Profiling by inspection found three avoidable costs:

1. Every attention layer re-ran uniformity/branch checks with `.all()`/`bool()` on
   GPU tensors and re-built or re-checked masks. Each of those is a host-device
   synchronisation, multiplied by 24 layers per forward pass.
2. `PagedKVCache.read` validated `seq_lens`/block-table bounds with `.max()`/`.min()`
   on GPU tensors *per layer*, then gathered a dense K/V copy per layer.
3. The greedy sampler looped over rows calling `.item()` once per request per step.

## Decision

* `AttentionMetadata.prepare()` runs once per forward pass: resolves batch
  uniformity, validates block-table bounds once, and caches boolean/additive masks.
  Backends consume `metadata.boolean_mask` / `metadata.additive_mask` /
  `metadata.uniform_batch`; no per-layer synchronisation or mask rebuild remains.
* `PagedKVCache.read` / `ContiguousKVCache.read` accept an optional precomputed
  `length` and `validate=False` for trusted per-step metadata. Direct calls keep
  validation on by default, so API-level error tests still pass.
* Decode metadata from `InputBuilder` sets `needs_token_select=False`; Attention
  skips the per-layer `index_select` compaction for unpadded decode rows.
* New `triton_paged` attention backend: a decode-only Triton kernel walks the block
  table directly (`forward_paged`), maps GQA heads inside the kernel (no
  `repeat_kv` copy), and never materialises a dense KV tensor. Prefill falls back
  to the dense path; prefill still gathers pages.
* Greedy sampling has a batch fast path: one `argmax` and one host copy per step.
* `FlatSlotKVCache.write` no longer runs its `.max()`/`.min()` slot-bound check
  per layer: `AttentionMetadata.prepare` checks `slot_mapping` once per forward
  and `Attention` passes `validate=False` on the prepared path.  Direct cache
  API calls still validate by default.

## Verification and limitations

* CPU: `tests/unit/test_paged_attention.py` compares the block-walking reference
  algorithm against eager attention for non-contiguous blocks, ragged lengths,
  partial final blocks, GQA and non-power-of-two head dims; `252` CPU/MPS tests pass.
* GPU: `tests/gpu/test_paged_attention_gpu.py` is the hardware parity test for
  `triton_paged`; it is marked `gpu` and must be run on the CUDA host.
* P0 measurement: `benchmarks/bench_paged_decode.py` compares `sdpa` (gather) with
  `triton_paged` (direct reads) per layer; `bench_serving.py --attention-backend
  triton_paged` measures the end-to-end path. Neither has GPU numbers yet in this
  iteration — do not claim a speedup until they run.
* CUDA graphs are deliberately **not** part of this first P0 change; they are the
  next step after the sync/gather reduction is measured.
