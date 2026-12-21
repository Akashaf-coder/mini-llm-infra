# 0009 — P1/P2 validation features and optional CUDA graph decode

**Status**: accepted (code prepared 2026-12-15; GPU validation 2026-12-16 — serving rows later invalidated by decision 0010; see the errata)

## Why this change exists

The 4090 rental is billed by time, so P0, P1 and P2 are prepared and validated in
one session.  They remain separate configurations and result directories; one
variable per experiment is still enforced.

## New opt-in scheduler behaviour

`SchedulerConfig` gains two default-false switches:

* `chunked_prefill`: reserve the full prompt blocks at admission, but give the
  scheduler only `max_num_batched_tokens` worth of prompt tokens per step.  A
  `Request.prefill_tokens_done` cursor and `BatchPlan.token_starts` describe the
  prompt slice.  `Engine._run_plan` samples only rows whose prompt completed; a
  partial chunk writes its K/V and remains RUNNING for the next chunk.
* `enable_preemption`: if a decode request cannot grow its block table, evict a
  running victim, release its blocks, and re-queue it.  This is a **recompute**
  policy: the victim's generated tokens are discarded and it is prefilled again
  from the original prompt.  No swap is implemented.  The victim is skipped for
  re-admission in the same scheduling step to avoid immediate thrash; the
  `preemptions` counter records every eviction.

Default `False` keeps every existing v1 scheduler test and result unchanged.

## P1 measurement additions

* `generate_greedy_batch_no_cache` (`generation.py`): right-padded batched
  full-prefix recomputation, the missing batch 2/4/8 control.
* `benchmarks/bench_batch_kv.py`: batch 1/2/4/8 uncached vs cached paged engine.
* `bench_serving.py --serving-repeat N`: keeps each repeat row and adds summary
  rows with TTFT/TPOT/E2E P50/P95/P99 and median throughput.
* BF16 uses the existing `--dtype bfloat16` path; configs are in
  `configs/benchmarks/p1_*.yaml`.
* `scripts/tune_triton_kernel.py` was already added in P0 and is wired into the
  single-session script.

## Optional CUDA graph decode (P0 extension)

`ModelRunner(use_cuda_graph=True)` (and `InferenceEngine.from_config(...,
use_cuda_graph=True)`, `bench_serving.py --cuda-graph`) captures a decode graph per
batch size, **only** for `triton_paged` + paged cache.  The captured graph:

* keeps static input, position, metadata and block-table buffers, padded to
  `cache.num_blocks`; each replay copies the current step into them;
* bypasses host-side input validation and `metadata.prepare` during capture
  (`validate_inputs=False`, `prepare_metadata=False`); the engine already built and
  validated those values;
* still lets a non-CUDA, non-paged or non-`triton_paged` call fall back to the
  ordinary path, and is off by default.

It is deliberately narrow: no graph for prefill, no graph across dynamic batch-size
shapes (one capture per decode batch size), and no attempt to capture sampling.

## Evidence and limits

* CPU: `262 passed, 22 deselected`; lint/mypy clean.  Added tests cover chunked
  prompt slicing, sampling only completed rows, preemption release/recompute,
  batched no-cache parity and CUDA-graph plumbing fallback.
* GPU: 23/23 CUDA tests pass (including the later prefill-fallback parity test) on the 4090 D, including `triton_paged` and the CUDA-graph
  parity test. `scripts/run_all_p0_p1_p2.sh` completed all 11 stages (after the
  preemption-order fix in `74f00cf`); raw rows and caveats are in the 2026-12-16 report.
* The single-session runner is `scripts/run_all_p0_p1_p2.sh`; it gates on the GPU
  tests and keeps logs in `.p0p1p2_logs/`.
