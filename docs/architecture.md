# Architecture

This document is the contract between components. It states the tensor layouts, the
data flow, and exactly where a KV cache write happens — the three things every later
change depends on.

## 1. Layers of the system

```
Client / benchmark driver
        │  add_request(prompt, SamplingParams)
        ▼
InferenceEngine ───────────────────────────────────────────────┐
  ├── Scheduler (FCFS: waiting → running → finished)            │
  │     └── BlockAllocator + BlockTable (physical KV ownership) │
  ├── InputBuilder   (BatchPlan → padded tensors + metadata)     │
  ├── ModelRunner    (one forward per plan)                      │
  └── Sampler        (greedy / top-k / top-p, seeded generators) │
        │                                                       │
        ▼                                                       ▼
  CausalLMModel                                      KVCache (contiguous | paged)
  ├── Embedding                                              ▲
  ├── DecoderLayer × L                                       │ write/read
  │     ├── RMSNorm → Attention(backend) → residual           │
  │     └── RMSNorm → MLP(SwiGLU) → residual                  │
  ├── final RMSNorm                                          │
  └── LM head ────────────────────────────────────────────────┘
        │
        ▼
  Attention backend: eager | sdpa | triton | triton_paged
```

The engine never does tensor maths; the model never allocates memory. The only
shared mutable state is the cache and the block allocator, both owned by the engine.

## 2. Canonical tensor layouts

| Object | Shape | Dtype | Notes |
|---|---|---|---|
| `input_ids` | `[batch, seq]` | `int64` | right-padded; padding is masked |
| `positions` | `[batch, seq]` | `int64` | absolute, `0..kv_len-1`; decode passes `kv_len-1` |
| hidden states | `[batch, seq, hidden]` | model dtype | |
| `q_proj` output | `[batch, seq, num_heads, head_dim]` | model dtype | before transpose |
| `k_proj` / `v_proj` output | `[batch, seq, num_kv_heads, head_dim]` | model dtype | GQA: fewer KV heads |
| backend `q` | `[batch, num_heads, q_len, head_dim]` | model dtype | |
| backend `k`, `v` | `[batch, num_kv_heads, kv_len, head_dim]` | model dtype | `kv_len` includes this step's tokens |
| cache write | `[num_valid_tokens, num_kv_heads, head_dim]` | cache dtype | flattened, gathered by `token_indices` |
| cache storage | `[num_layers, 2, num_slots, num_kv_heads, head_dim]` | cache dtype | `2` = K, V |
| logits | `[batch, seq, vocab]` or `[num_logits, vocab]` | float32 | `logit_indices` selects rows |

`slot` is the physical unit: one slot stores **one token** of K and V for every
layer. `num_slots = num_blocks * block_size`, and a block is a contiguous run of
`block_size` slots.

## 3. Request lifecycle

```
WAITING ──admit──▶ RUNNING ──finish/abort──▶ FINISHED / FAILED
   │                  │
   └──abort───────────┴──▶ FAILED
```

Illegal transitions raise immediately (`Request.transition_to`). The scheduler is
the only component that changes status.

## 4. One engine step

1. `scheduler.schedule(now)` → `SchedulerOutput{prefill: BatchPlan?, decode: BatchPlan?}`.
   While planning, the scheduler reserves slots (`BlockTable.append_slots(n)`), so by
   the time planning returns, every token of this step already has a physical slot.
2. `InputBuilder` turns each plan into a `ModelInput`:
   * prefill: right-padded prompt batch, `q_lens = prompt_len`, `positions = arange(len)`;
   * decode: `q_len = 1` per request, `positions = kv_len - 1`;
   * `token_indices` (which padded positions are real) and `logit_indices` (last valid
     position per row).
   `CausalLMModel.forward` calls `metadata.prepare(seq, cache)` once: it resolves
   batch uniformity, validates block-table bounds and precomputes/caches the
   attention masks.  Backends and `cache.read(..., length=..., validate=False)` then
   reuse that result instead of synchronising per layer (P0: see
   `docs/decisions/0008-p0-step-overhead.md`).
3. `ModelRunner.prefill/decode` → one forward → logits `[batch, vocab]`.
   With `use_cuda_graph=True` and `triton_paged`, decode replays a static graph
   per batch size; prefill and other backends stay eager.
4. `Sampler` picks one token per request; `Request.append_output_token` records its
   timestamp (TTFT for the first one, ITL for the rest).
5. Requests that hit `max_new_tokens` or a stop token are finished; the scheduler
   releases their blocks (immediately in serial/continuous mode, at batch drain in
   static mode — that difference *is* the static-batching experiment).

Prefill and decode are separate forward passes in one step. This is deliberate: a
single padded batch cannot contain both without making one phase pay the other's
shape. See `docs/decisions/0003-prefill-decode-split.md`.

## 5. Where the KV cache is written and read

The **only** write/read site is `mini_llm_infra/model/attention.py`:

```python
q = rope(q_proj(h))  # [B, S, H,  D]
k = rope(k_proj(h))  # [B, S, Hkv, D]
v = v_proj(h)  # [B, S, Hkv, D]

if cache is None:  # reference path: attention over the current batch only
    out = backend(q, kᵀ, vᵀ, metadata)
else:
    cache.write(layer_idx, k[token_indices], v[token_indices], slot_mapping)  # (1)
    if decode and cache is paged and backend.supports_paged_cache:
        out = backend.forward_paged(q, cache, metadata, layer_idx)  # direct block reads
    else:
        view = cache.read(layer_idx, kv_lens, block_tables)  # (2)
        out = backend(q, view.k, view.v, metadata)  # (3)
```

1. **write**: only the *valid* tokens of the batch are scattered, using
   `slot_mapping` produced by the scheduler. Padded positions are never written.
2. **read**: `contiguous` returns a view of the request's region (no copy);
   `paged` gathers blocks into a dense `[B, Hkv, max_len, D]` tensor. The
   `triton_paged` backend bypasses this gather during decode and reads blocks
   directly through the block table (`supports_paged_cache = True`,
   `forward_paged`); prefill still uses the gather path. The gather cost remains
   measured by `bench_paged_decode`.
3. **kernel**: the backend sees identical inputs for both cache types, so switching
   `eager → sdpa` changes exactly one variable.

Slot mapping invariant (unit-tested):

```
slot   = block_table[position // block_size] * block_size + (position % block_size)
```

## 6. Cache geometry

| Backend | Storage view | Per-request unit | Read cost |
|---|---|---|---|
| `contiguous` | `[max_num_seqs, max_seq_len, H, D]` per layer | whole region reserved up-front | O(1) slice |
| `paged` | `[num_blocks * block_size, H, D]` per layer | `ceil(tokens / block_size)` blocks | O(tokens) gather |

Both allocate the same total slots (`num_blocks * block_size`) so experiments compare
memory *policies*, not memory *sizes*.

## 7. Adding an attention backend

Implement `forward(q, k, v, *, metadata, scale)` in
`src/mini_llm_infra/kernels/`, register it in `kernels/__init__.py`, and add:
a CPU parity test against `eager`, plus a GPU test fenced by `pytest.mark.gpu`.
Nothing else changes — that is the point of keeping the cache out of the backend.

## 8. Adding a real model

Implement `ModelAdapter` (`model/adapters/base.py`): config translation, a pure
`map_weight_name`, and `to_hf_state_dict` for the reference comparison. Weight
loading must fail on missing/unexpected/shape-mismatch by default. See
`model/adapters/qwen2.py` — the Qwen2 adapter reproduces HF logits exactly
(`max |Δlogit| = 0.0` with `Qwen2-0.5B`, float32, CPU).

## 9. Known simplifications

| Simplification | Consequence | Where it is measured |
|---|---|---|
| Right-padded prefill batches | wasted FLOPs on mixed lengths | `padding_waste_tokens` in engine stats |
| Paged read gathers in the default path | extra copy per layer per step | `bench_kv_cache` paged vs contiguous; `triton_paged` decode avoids it |
| Preemption is opt-in and recomputes | default request stalls (and eventually errors); victim's generated tokens are re-generated | `starved_steps`, `preemption` stats; `enable_preemption` flag |
| Triton kernel: decode only | prefill falls back to eager | `prefill_fallbacks` counter |
| Chunked prefill is opt-in | default long prompt still waits for a full token budget | `chunked_prefill` flag; `token_starts` in `BatchPlan` |
| CUDA graph is opt-in and decode-only | default path launches eagerly; one graph per decode batch size | `--cuda-graph`, `use_cuda_graph` flag |
