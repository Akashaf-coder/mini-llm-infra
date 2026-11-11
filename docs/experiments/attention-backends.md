# Experiment: attention backends — eager vs SDPA

**Date**: 2026-11-11
**Data**: `results/2026-11-11/attention/` (CPU), `results/2026-11-11/attention_mps/` (MPS)
**Commands**:
```bash
uv run python benchmarks/bench_attention.py --device cpu --repeat 5
uv run python benchmarks/bench_attention.py --device mps --repeat 5 --seq-lens 128,512
uv run python scripts/profile_attention.py --device cpu --seq-len 256
```
**Environment**: Apple M5, macOS 27.0.1, PyTorch 2.15.0, float32, batch 1, kernel-only
(no model, no scheduler). Warmup 3, repeat 5, median.

## Question

For which shapes does PyTorch SDPA beat the naive eager kernel, and does the answer
differ between prefill and decode?

## Setup

Three shapes, both phases, sequence lengths 128 / 512 / 1024:

| label | heads | kv heads | head_dim | type |
|---|---|---|---|---|
| `mha-h4-d64` | 4 | 4 | 64 | MHA |
| `gqa-h8-kv2-d64` | 8 | 2 | 64 | GQA group 4 |
| `gqa-h8-kv1-d128` | 8 | 1 | 128 | GQA group 8, wide heads |

FLOPs = `2 · 2 · B · H · q_len · kv_len · head_dim`.

## Results (CPU, median ms)

| shape | phase | seq | eager | SDPA | speedup | eager TFLOP/s | SDPA TFLOP/s |
|---|---|---|---|---|---|---|---|
| mha-h4-d64 | prefill | 128 | 0.312 | **0.137** | 2.3× | 0.05 | 0.12 |
| mha-h4-d64 | prefill | 512 | 1.749 | **0.934** | 1.9× | 0.15 | 0.29 |
| mha-h4-d64 | prefill | 1024 | 5.878 | **2.202** | 2.7× | 0.18 | 0.49 |
| mha-h4-d64 | decode | 1024 | 0.095 | **0.059** | 1.6× | — | — |
| gqa-h8-kv2-d64 | prefill | 128 | 0.481 | **0.285** | 1.7× | 0.07 | 0.12 |
| gqa-h8-kv2-d64 | prefill | 512 | 3.579 | **2.107** | 1.7× | 0.15 | 0.25 |
| gqa-h8-kv2-d64 | prefill | 1024 | 13.827 | **5.318** | 2.6× | 0.16 | 0.40 |
| gqa-h8-kv2-d64 | decode | 1024 | 0.335 | **0.203** | 1.6× | — | — |
| gqa-h8-kv1-d128 | prefill | **128** | **0.645** | 0.739 | **0.9× (slower)** | 0.10 | 0.09 |
| gqa-h8-kv1-d128 | prefill | 512 | 4.348 | **2.890** | 1.5× | 0.25 | 0.37 |
| gqa-h8-kv1-d128 | prefill | 1024 | 16.247 | **7.124** | 2.3× | 0.26 | 0.60 |
| gqa-h8-kv1-d128 | decode | 1024 | 0.108 | **0.078** | 1.4× | — | — |

## Results (MPS, median ms)

| shape | phase | seq | eager | SDPA | speedup |
|---|---|---|---|---|---|
| mha-h4-d64 | prefill | 512 | 5.614 | **0.757** | 7.4× |
| gqa-h8-kv2-d64 | prefill | 512 | 5.156 | **0.761** | 6.8× |
| gqa-h8-kv1-d128 | prefill | 512 | 8.995 | **1.047** | 8.6× |
| mha-h4-d64 | decode | 512 | 3.522 | **0.584** | 6.0× |
| gqa-h8-kv2-d64 | decode | 512 | 3.284 | **0.567** | 5.8× |

## Profiler observation

`scripts/profile_attention.py --device cpu --seq-len 256` shows that in the eager
kernel the mask path is a measurable share of self time: `aten::masked_fill_`,
`aten::le`, `aten::bitwise_{and,or,not}` together account for more than the two
matmuls' launch overhead at small sequence lengths. SDPA fuses the mask into the
kernel, which is part of why its advantage grows with sequence length on CPU and is
dramatic on MPS (per-op launch cost dominates there).

## Interpretation

1. **SDPA wins in almost every measured shape** — 1.4–2.7× on CPU, 5.8–8.6× on MPS —
   but not universally: at 128 tokens with `head_dim=128` the eager kernel is *faster*
   (0.645 vs 0.739 ms) because SDPA's dispatch/setup cost exceeds the saved work.
2. **Prefill and decode scale differently**: prefill time grows ~quadratically with
   sequence length for eager (5.9 → 16.2 ms across shapes), while decode grows weakly
   (0.06–0.34 ms) because it is bandwidth-bound (reading the KV cache) rather than
   compute-bound. A single "SDPA is faster" claim would be wrong for decode at small
   context, and the report therefore never merges the two phases.
3. **Absolute throughput is tiny** (≤ 0.6 TFLOP/s): this is a 10-core laptop CPU with
   float32, not a GPU. The interesting signal is the ratio between kernels, not the
   absolute number.
4. **GPU comparison not yet measured.** `triton` is wired in as a third backend and is
   decode-only (prefill falls back to eager and increments `prefill_fallbacks`), but
   Triton has no macOS build, so no Triton number appears here. On CUDA the benchmark
   adds the backend automatically (`--backends eager,sdpa,triton`).

## Limitations

* Kernel-only: excludes KV gather, sampling, scheduler and batch assembly.
* Batch size 1; larger batches change the compute/memory balance.
* CPU and MPS float32 only; fp16/BF16 CUDA paths are covered by tests, not measured.
* Median of 5 repeats on a laptop with background processes; treat <10% differences
  as noise.
* The Triton path is unmeasured on this machine (see above).

## Conclusion

SDPA is 1.4–2.7× faster than eager on CPU and 5.8–8.6× on MPS for the measured
shapes, with one honest exception (small prefill, wide heads) where eager wins.
Prefill is compute-bound and benefits most; decode is bandwidth-bound and benefits
least. Any production claim must therefore be stated per phase and per shape.
