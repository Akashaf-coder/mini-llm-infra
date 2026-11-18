# 0006 — GPU serving numbers need a real warmup and a matched attention backend

**Status**: accepted (found on the RTX 4090 run, 2026-11-19)

## Context

The first GPU serving comparison reported:

```
tiny  fixed:  ours 3622 ms / 282 tok/s / TTFT 1706 ms   vs  HF 461 ms / 2222 tok/s / TTFT 23 ms
qwen2 fixed:  ours 2857 ms / 179 tok/s / TTFT  577 ms   vs  HF 1026 ms / 499 tok/s / TTFT 47 ms
```

An 8× throughput gap and a 74× TTFT gap cannot come from batching policy alone. Two
measurement defects explain most of it:

1. **Our engine ran first in the process.** The first forward pays CUDA context
   creation, kernel module loading and cuDNN/cuBLAS workspace setup for the exact
   prefill shape — 1.5 s of it landed inside TTFT. The HF baseline, measured second,
   inherited a warm device.
2. **Different kernels.** Our engine defaulted to `eager` attention while HF uses fused
   SDPA. The GPU attention experiment in the same run measures SDPA at 1.7× (decode) and
   up to 7.1× (prefill) faster than eager, so this alone is a large confound.

A device-level warmup (one fp16 matmul loop) was not enough: the expensive first call is
the *model's own* prefill at the measured shape.

## Decision

* `benchmarks/common.warmup_device()` initialises the context before anything is timed.
* `bench_serving` additionally runs one real prefill+decode through the engine and one
  per-shape HF forward before measuring, and builds the HF model once instead of
  reloading the checkpoint per workload.
* `bench_serving --attention-backend` defaults to `sdpa` on CUDA, so the comparison
  holds the kernel constant, and the choice is recorded in `config.yaml`.
* Benchmarks that measure several configurations (`bench_scheduler`) also warm up, so
  configuration #1 is not the cold one.

## Outcome (after the fix)

Two re-runs were needed, and the second one found a second defect of the same family:

* device warmup + matched SDPA took the tiny-model gap from 5.2× to ~3×, but TTFT on the
  first workload stayed at 1 170 ms;
* the cause was `max_num_batched_tokens = longest_prompt + 1`: with eight 512-token
  prompts exactly **one** prefill fit per step, so the engine ran ~2 sequences at a time
  while the HF baseline prefilled all eight in one pass. The budget is now
  `max(2048, longest_prompt × max_num_seqs)`.

Final, quotable result (unchanged conclusion, corrected magnitude): the engine is
**1.24× slower on the tiny model** and **1.91×/2.05× slower on Qwen2-0.5B** than HF on
the GPU, against 1.04×/1.44× *faster* on CPU.

## Consequences

* Serving numbers from the first GPU pass are kept in the dataset but **are not used for
  any conclusion**; the re-measured `results/2026-11-19/serving*/` is the one quoted.
* The 12.2× batching win and the 1.15–1.95× KV-cache numbers are unaffected: they come
  from experiments that warm up per configuration and never compare against HF.
* Any future cross-implementation benchmark must state *who runs first* and *which
  kernel each side uses* — otherwise it measures process warmup, not the engine.
