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

## GPU results (RTX 4090, fp16)

**Data**: `results/2026-11-19/kv_cache/` — NVIDIA RTX 4090 24 GB, driver 595.58.03,
torch 2.15.0+cu132, CUDA 13.2, fp16, batch 1, median of 30 repeats after 10 warmups.
Same tiny model (821 K parameters).

End-to-end latency (ms):

| prompt / output | no cache | contiguous | paged | speedup vs no cache |
|---|---|---|---|---|
| 128 / 32 | 149.9 | **130.9** | 144.5 | 1.15× |
| 128 / 128 | 576.7 | **497.6** | 551.7 | 1.16× |
| 512 / 128 | 559.5 | **491.7** | 544.0 | 1.14× |
| 1024 / 256 | 1 215.9 | **1 007.3** | 1 106.4 | 1.21× |
| 2048 / 32 | 224.3 | 128.1 | **141.4** | 1.75× |
| 2048 / 128 | 949.5 | **530.9** | 586.7 | 1.79× |
| 2048 / 256 | 1 948.4 | **1 001.9** | 1 171.4 | 1.95× |

TPOT (ms per decoded token) — the number that explains everything:

| prompt / output | no cache | contiguous | paged |
|---|---|---|---|
| 128 / 32 | 4.69 | 4.03 | 4.48 |
| 512 / 256 | 4.54 | 4.08 | 4.33 |
| 2048 / 32 | 7.03 | 3.90 | 4.32 |
| 2048 / 256 | 7.62 | 3.90 | 4.56 |

Prefill (ms, unchanged by the cache):

| prompt | 128 | 512 | 1024 | 2048 |
|---|---|---|---|---|
| contiguous | 5.34 | 5.37 | 5.44 | 7.20 |
| paged | 5.72 | 5.74 | 5.82 | 7.58 |

### Why 1.15–1.95× and not 56×

**TPOT is ~4 ms per token regardless of cache backend or context length**, which caps a
single request at ~250 output tokens/s. On this host the step cost is dominated by
per-step overhead — Python bookkeeping, kernel launches, and the synchronisation behind
each `.item()` — not by arithmetic: an 821 K-parameter model's forward pass is a few
microseconds of real GPU work. The cache removes repeated *compute*, which was not the
bottleneck, so it barely moves the wall clock. Where the uncached path does more work
per step (2048-token prefixes at 256 outputs), the saving grows to ~1.95×.

The same experiment on CPU (`results/2026-11-11/kv_cache/`) shows 3.2×–56.4× because
there the arithmetic *is* the bottleneck. Both numbers are true; they describe different
bottlenecks, and the pair is the most useful result in this project.

Prefill, by contrast, is nearly free on the GPU: 5.3 ms for 128 tokens and 7.2 ms for
2048 — a 16× length increase costs 35% more time, so the O(n²) term is invisible at
these sizes and the fixed launch cost dominates.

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
5. **On a GPU the cache is nearly irrelevant at this scale** (1.15–1.95×) because the
   step is overhead-bound at ~4 ms; the CPU result of 3.2–56.4× does not transfer, and
   neither number is wrong — they measure different bottlenecks. What transfers is the
   *mechanism*: the uncached path's work per token grows with context, and TPOT for the
   cached path stays flat (3.8–4.1 ms vs 4.3–7.6 ms at 2048).
6. **MPS is slower than CPU for this model**: 285–395 ms e2e versus 23–31 ms, and TPOT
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
tokens at 2048 context). Its wall-clock payoff depends entirely on what the bottleneck
is:

* **CPU**: 3.2×–56.4×, because arithmetic dominates and the cache removes it;
* **RTX 4090**: 1.15×–1.95×, because each step costs ~4 ms of overhead regardless, so
  the removed arithmetic was never on the critical path.

The GPU number is the more instructive one: at this model size the engine is
launch/synchronisation-bound, which is why the roadmap's next items are CUDA graphs and
fewer host-device syncs rather than more cache tricks.
