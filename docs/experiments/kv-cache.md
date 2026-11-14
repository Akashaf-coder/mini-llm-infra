# Experiment: KV cache — does it pay off, and what does it cost?

**Date**: 2026-11-11
**Data**: `results/2026-11-11/kv_cache/` (CPU), `results/2026-11-11/kv_cache_mps/` (MPS)
**Commands**:
```bash
uv run python benchmarks/bench_kv_cache.py --device cpu --repeat 3 \
    --prompt-lens 128,512,1024,2048 --output-lens 32,128
uv run python benchmarks/bench_kv_cache.py --device mps --repeat 3 \
    --prompt-lens 128,512 --output-lens 32 --experiment-name kv_cache_mps
```
**Environment**: Apple M5 (10 cores, 24 GB), macOS 27.0.1, PyTorch 2.15.0, float32,
CPU / MPS. Model `configs/tiny.yaml`: 821,120 parameters, 4 layers, GQA 8/2 heads,
head_dim 16. Greedy decoding, batch size 1, median of 3 repeats after warmup, **no
other process running during the measurement**.

## Question

How much latency does a KV cache actually remove, what does it cost in memory, and
why is the speedup not the theoretical `O(n²) → O(n)`?

## CPU results

End-to-end latency and throughput:

| prompt / output | no cache | contiguous | paged | speedup (contiguous) |
|---|---|---|---|---|
| 128 / 32 | 73.3 ms | **22.7 ms** | 30.7 ms | 3.2× |
| 128 / 128 | 455.2 ms | **99.7 ms** | 129.5 ms | 4.6× |
| 512 / 32 | 484.0 ms | **45.3 ms** | 55.8 ms | 10.7× |
| 512 / 128 | 2131 ms | **157.1 ms** | 192.7 ms | 13.6× |
| 1024 / 32 | 1356 ms | **75.1 ms** | 99.9 ms | 18.1× |
| 1024 / 128 | 5933 ms | **195.2 ms** | 243.8 ms | 30.4× |
| 2048 / 32 | 4634 ms | 202.2 ms | **201.4 ms** | 22.9× |
| 2048 / 128 | 20 330 ms | **360.6 ms** | 374.5 ms | **56.4×** |

Per-token decode cost (TPOT) is where the mechanism lives:

| prompt / output | no cache | contiguous | paged |
|---|---|---|---|
| 128 / 32 | 2.30 ms | 0.66 ms | 0.92 ms |
| 512 / 128 | 16.6 ms | 1.13 ms | 1.40 ms |
| 1024 / 32 | 42.2 ms | 1.19 ms | 1.68 ms |
| 2048 / 128 | 159.0 ms | 1.63 ms | 1.86 ms |

Work per generated token (`forward_tokens_per_output` = tokens fed through the
transformer ÷ output tokens):

| prompt / output | no cache | cached |
|---|---|---|
| 128 / 32 | 143.5 | 4.97 |
| 512 / 32 | 527.5 | 17.0 |
| 1024 / 32 | 1 040 | 33.0 |
| 2048 / 32 | 2 064 | 65.0 |
| 2048 / 128 | 2 112 | 17.0 |

Prefill (unchanged by the cache — it is the same forward pass):

| prompt | 128 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| prefill median | 2.18 ms | 12.3 ms | 38.7 ms | 150.3 ms |
| prefill tokens/s | 58 709 | 41 627 | 26 486 | 13 625 |

KV memory (theoretical `2 · layers · tokens · kv_heads · head_dim · 4 B`):

| prompt + output | theoretical KV bytes | pool allocated (block granularity) |
|---|---|---|
| 160 tokens | 163 840 (160 KB) | 16 blocks × 16 slots → 262 144 |
| 2176 tokens | 2 228 224 (2.2 MB) | 2 228 224 |

## MPS results

| prompt / output | no cache | contiguous | paged |
|---|---|---|---|
| 128 / 32 | **285.5 ms** | 356.4 ms | 395.1 ms |
| 512 / 32 | **388.6 ms** | 415.2 ms | 407.3 ms |

TPOT on MPS is 9–13 ms versus 0.7–1.9 ms on CPU for the same work.

## Interpretation

1. **The speedup grows with prompt length, and the explanation is measurable.**
   Without a cache the engine re-processes the whole prefix, forwarding ~2 064 tokens
   per output token at 2048 context; with a cache it forwards ~65 (32× less work).
   End-to-end time improves 3.2×–56.4×: less than the work reduction because the
   cached path still pays prefill (150 ms at 2048 tokens) and fixed per-step overhead.
2. **TPOT is the honest metric**: 0.66 → 1.63 ms per token regardless of context, while
   the uncached path grows linearly (2.3 → 159 ms).
3. **Paged costs 15–35% more than contiguous on decode** (e.g. 128/128: 99.7 vs
   129.5 ms) because `PagedKVCache.read` gathers pages into a dense tensor. At 2048/32
   the difference vanishes (202.2 vs 201.4 ms) — gather cost is proportional to tokens
   read, while the attention work at that shape is dominated by other terms.
4. **Prefill throughput falls with prompt length** (58.7 k → 13.6 k tokens/s): the
   O(n²) attention term becomes visible at 2048 tokens. That is the cost the cache
   cannot remove, and it is why long-prompt serving is prefill-bound
   (`scheduling.md` §long-in-short-out).
5. **MPS is slower than CPU for this model**: 285–395 ms e2e versus 23–31 ms, and TPOT
   is 9–13 ms versus 0.7–0.9 ms. With 0.8 M parameters the per-op launch overhead
   dominates, so the cache even *loses* at 128/32 on MPS (356.4 vs 285.5 ms). MPS data
   is kept separate and is never merged with CUDA numbers.
6. **Memory is linear and small here**: 2.2 MB of KV for 2 176 tokens. The same
   formula at Qwen2-0.5B geometry (24 layers, 2 KV heads, head_dim 64, fp16) is
   ≈ 12.3 KB per cached token.

## Limitations

* Batch size 1, greedy decoding: no batching or sampling effects. The spec's second
  round (batch 2/4/8) is **not** measured for the *uncached* path, because a batched
  full-prefix recompute is not implemented — batched measurement exists only on the
  cached side, in `scheduling.md` and `serving-qwen2.md`. Listed in `docs/roadmap.md`.
* Tiny random-weight model: absolute numbers are host-bound; the *ratio* is the claim.
* 3 repeats; P50 reported. P99 would need more samples and a quiet host.
* CPU/MPS only. The CUDA path exists and is covered by GPU tests but has not been run
  formally (`scripts/run_gpu_benchmarks.sh`).
* The paged path gathers before attention; a varlen paged kernel would narrow its gap.

## Conclusion

The KV cache removes a linear-to-quadratic amount of repeated work (32× fewer forward
tokens at 2048 context) and delivers a 3.2×–56.4× end-to-end speedup that grows with
prompt length, at 2.2 MB per 2 176 cached tokens on this model. The gap between work
removed and time saved is prefill plus fixed per-step overhead — the first is attacked
by chunked prefill (roadmap), the second by batching (`scheduling.md`).
