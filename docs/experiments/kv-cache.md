# Experiment: KV cache — does it pay off, and what does it cost?

**Date**: 2026-11-11
**Data**: `results/2026-11-11/kv_cache/` (CPU) and `results/2026-11-11/kv_cache_mps/` (MPS)
**Command (CPU)**:
```bash
uv run python benchmarks/bench_kv_cache.py --device cpu --repeat 3 \
    --prompt-lens 128,512,1024,2048 --output-lens 32,128
```
**Command (MPS)**: `--device mps --prompt-lens 128,512 --output-lens 32`

**Environment**: Apple M5 (10 cores, 24 GB), macOS 27.0.1, PyTorch 2.15.0, CPU / MPS,
float32. Model: `configs/tiny.yaml`, 821,120 parameters, 4 layers, GQA 8/2 heads,
head_dim 16. Greedy decoding, batch size 1, median of 3 repeats after warmup.

## Question

How much latency does a KV cache actually remove for a decoder-only transformer,
what does it cost in memory, and why is the speedup not the theoretical
`O(n²) → O(n)`?

## CPU results (median of 3)

End-to-end latency and throughput:

| prompt / output | no cache | contiguous | paged | speedup (contiguous) |
|---|---|---|---|---|
| 128 / 32 | 212.4 ms | **81.3 ms** | 85.8 ms | 2.6× |
| 128 / 128 | 1106 ms | **282.3 ms** | 294.9 ms | 3.9× |
| 512 / 32 | 1102 ms | **135.4 ms** | 157.6 ms | 8.1× |
| 512 / 128 | 4386 ms | **367.7 ms** | 403.7 ms | 11.9× |
| 1024 / 32 | 2861 ms | **168.9 ms** | 186.6 ms | 16.9× |
| 1024 / 128 | 15 691 ms | **526.8 ms** | 586.2 ms | 29.8× |
| 2048 / 32 | 13 078 ms | 427.1 ms | **408.2 ms** | 32.0× |
| 2048 / 128 | 32 912 ms | **521.4 ms** | 597.4 ms | 63.1× |

Per-token decode cost (TPOT) is where the mechanism lives:

| prompt / output | no cache | contiguous | paged |
|---|---|---|---|
| 128 / 32 | 6.64 ms | 2.33 ms | 2.55 ms |
| 1024 / 32 | 89.5 ms | 3.16 ms | 3.75 ms |
| 2048 / 128 | 257.2 ms | 2.58 ms | 3.21 ms |

Work per generated token (`forward_tokens_per_output` = tokens fed through the
transformer ÷ output tokens):

| prompt / output | no cache | cached |
|---|---|---|
| 128 / 32 | 143.5 | 4.97 |
| 512 / 32 | 527.5 | 17.0 |
| 2048 / 32 | 2 064 | 65.0 |
| 2048 / 128 | 2 112 | 17.0 |

Prefill time is unchanged by the cache (it is the same forward pass):

| prompt | 128 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| prefill (median) | 8.5 ms | 31.8 ms | 71.9 ms | 201 ms |
| prefill tokens/s | 15 135 | 16 125 | 14 232 | 10 209 |

KV memory (theoretical `2 · layers · tokens · kv_heads · head_dim · 4 B`):

| prompt + output | KV bytes | KV bytes at block pool size |
|---|---|---|
| 160 tokens | 163 840 (160 KB) | pool = 16 blocks × 16 = 256 slots → 262 KB |
| 2176 tokens | 2 228 224 (2.2 MB) | 2.2 MB |

## MPS results (median of 3)

| prompt / output | no cache | contiguous | paged |
|---|---|---|---|
| 128 / 32 | **392.5 ms** | 408.8 ms | 535.0 ms |
| 512 / 32 | 580.6 ms | **535.7 ms** | 490.1 ms |

TPOT on MPS is 12–18 ms versus 2–5 ms on CPU for the same work.

## Interpretation

1. **The speedup grows with prompt length, and the reason is measurable**: the
   uncached path re-processes the whole prefix, so it forwards ~2064 tokens per
   output token at 2048 context, against ~65 for the cached path (≈32× less work).
   The end-to-end speedup is smaller than the work reduction because decoding has a
   fixed per-step overhead (sampling, Python, tensor creation) that the cache cannot
   remove: at 128/32 the cache saves 32× work but only 2.6× wall time.
2. **TPOT is the honest metric**: it stays flat (~2–4 ms) for any context length on
   the cached path while growing linearly without a cache.
3. **Paged vs contiguous**: paged is 5–15% slower on decode except at one point
   (2048/32) where the difference is inside noise. The cost is the gather in
   `PagedKVCache.read` — a copy the contiguous cache does not need. That is the
   price paid for block management, and it is small at this scale; the benefit is
   capacity (see `paged-kv.md`).
4. **MPS is not automatically faster**: for a 0.8 M-parameter model, per-op launch
   overhead dominates, so MPS is *slower* than CPU and the cache can even look
   neutral (128/32: 392.5 vs 408.8 ms). MPS numbers are therefore never mixed with
   CUDA numbers, and are only used to catch device-plumbing regressions.
5. **Memory is small but grows linearly**: 2.2 MB of KV for 2176 tokens on this
   model; the same formula at Qwen2-0.5B scale (24 layers, 2 KV heads, head_dim 64)
   is `2·24·tokens·2·64·2 B` ≈ 12.3 KB per token.

## Limitations

* Batch size 1 and greedy decoding: no batching effects, no sampling cost.
* Tiny random-weight model: absolute numbers are dominated by host overhead.
* Only 3 repeats; P50 is reported, P99 would need more samples.
* CPU/MPS only — the CUDA path exists but has not been run formally yet
  (`scripts/run_gpu_benchmarks.sh`).
* The paged path gathers before attention; a varlen paged kernel would narrow the
  gap and is listed in the roadmap.

## Conclusion

The KV cache removes a linear-to-quadratic amount of repeated work (32× fewer
forward tokens at 2048 context) and produces a 2.6×–63× end-to-end speedup that
grows with prompt length, at the cost of 2.2 MB for 2 176 tokens on this model.
The gap between "work removed" and "time saved" is the fixed per-step overhead,
which is exactly what batching (see `scheduling.md`) then attacks.
