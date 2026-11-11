# 0004 — The Triton kernel covers decode only

**Status**: accepted (week 6)

## Context
The spec asks for at least one custom kernel in the benchmark, recommending online
softmax; full FlashAttention is optional. A tiled causal prefill kernel is
substantially more work (block-level masking, `q` blocks, head-dim masking).

## Decision
Implement the decode kernel (one query row per program, online softmax over KV
blocks) plus the three warm-up exercises (vector add, row softmax, tiled matmul).
Prefill requests on the `triton` backend delegate to `eager`, and the fallback is
counted and reported.

## Consequences
* No report may attribute prefill latency to the custom kernel.
* The algorithm is verified on CPU by `kernels/reference_online_softmax.py`, so the
  GPU test only has to confirm the translation.
* The prefill kernel is a well-scoped next task (`docs/roadmap.md`).
