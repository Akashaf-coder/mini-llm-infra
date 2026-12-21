# Corrected P0/P1/P2 GPU validation — RTX 4090 D, 2026-12-21

This is the clean, corrected rerun after the serving backend-selection bug fixed in
`d996b3d`. All tables use the clean result directories listed in `results/2026-12-21/`;
the superseded 2026-12-16 serving rows are retained only for the errata.

## Environment and run

- NVIDIA GeForce RTX 4090 D, 24.5 GB; driver 580.105.08
- Torch 2.15.0+cu132, CUDA 13.2, Triton 3.9.0, Python 3.12.3, transformers 5.22.2
- Repo commit `16480ad`, `git_dirty=false` for the selected result directories
- GPU gate: **22 GPU tests passed** at the initial run (`pytest -m gpu -q`); after the P0.5 prefill-parity test was added, **23 passed**
- `bash scripts/run_all_p0_p1_p2.sh`: **13 stages, all rc=0**
- Qwen2-0.5B weights downloaded from ModelScope; weights are not committed.

## P0 — fused paged decode and CUDA graph

### Per-layer paged decode, batch 8, Qwen2 geometry, p50 ms

One layer per call; CUDA events; warmup 10 / repeat 30 (`p0_paged_decode-1/`).
`sdpa` uses the dense gather path; `triton_paged` reads the block table directly.

| KV length | SDPA gather | triton_paged | speedup |
|---:|---:|---:|---:|
| 128 | 0.160 | 0.095 | 1.68x |
| 512 | 0.172 | 0.099 | 1.73x |
| 1024 | 0.167 | 0.123 | 1.36x |
| 2048 | 0.213 | 0.169 | 1.26x |

The kernel advantage is real and largest at short/medium contexts; it decreases as
decode becomes bandwidth-bound at 2048.

### Corrected Qwen2 serving, 5-repeat medians (batch 8, output 64)

Each row is a separate backend run with its own 5-repeat HF run; fixed prompt 256,
mixed prompts mean ~192. Times are wall ms per batch (medians over 5 repeats);
throughput = output tokens/s. Raw: `p0_serving_qwen2_*`.

| workload | backend | ours ms | HF ms | ours tok/s | HF tok/s | ours TTFT p50 | ours TPOT p50 |
|---|---|---:|---:|---:|---:|---:|---:|
| fixed | sdpa | 1054.3 | 820.8 | 485.6 | 623.7 | 26.6 | 16.3 |
| fixed | triton_paged | 1006.9 | 873.7 | 508.5 | 586.0 | 29.9 | 15.5 |
| fixed | triton_paged + CUDA graph | **285.2** | 923.1 | **1795.5** | 554.7 | 33.0 | **4.0** |
| mixed | sdpa | 1146.0 | 842.8 | 446.8 | 607.5 | 38.6 | 17.6 |
| mixed | triton_paged | 1036.7 | 888.2 | 493.9 | 576.4 | 50.7 | 15.6 |
| mixed | triton_paged + CUDA graph | **327.0** | 891.4 | **1565.7** | 574.4 | 52.4 | **4.3** |

Derived ratios:

- SDPA versus HF: ours is **1.28x slower** fixed, **1.36x slower** mixed.
- triton_paged vs HF: **1.15x slower** fixed, **1.17x slower** mixed.
- CUDA graph vs HF: **3.24x faster** fixed (`923.1/285.2`), **2.73x faster** mixed
  (`891.4/327.0`).
- CUDA graph vs the same-code sdpa: **3.70x faster** fixed, **3.50x faster** mixed.
- CUDA graph vs triton_paged without graph: **3.53x faster** fixed, **3.17x faster** mixed.

The graph is the P0 change that finally moves the end-to-end needle. TTFT is still
slightly worse than HF (the engine's prefill path does not use the graph), but TPOT
falls to ~4 ms/step and dominates the total. Note the five repeats were separate runs
per backend, not an interleaved A/B; HF medians vary ~10% between runs, so treat exact
ratios as approximate. All `environment.json` files record clean commit/dirty status.

## P0.5 profiling — where the graph-enabled time goes

Profiles were collected on the same GPU at commit `16480ad` using
`benchmarks/profile_serving.py` with Qwen2-0.5B, batch 8, prompt 256, output 64.
`engine_accounting` below is the un-instrumented full workload; decode steps profiled
separately (4 steps after an unprofiled prefill). Results: `profile_qwen2_*` (CSV/trace).

| path | wall ms | scheduler ms | prefill ms | decode ms | sampling ms | unaccounted ms |
|---|---:|---:|---:|---:|---:|---:|
| sdpa | 1537.0 | 38.0 | 31.4 | 1417.8 | 18.0 | 31.8 |
| triton_paged | 1579.6 | 41.5 | 44.9 | 1438.2 | 17.3 | 37.6 |
| triton_paged + CUDA graph | **327.1** | 29.7 | 41.5 | **7.4** | **216.4** | 32.1 |

Interpretation, with an important async caveat:

- For the **non-graph** paths, `decode_ms` is the dominant cost (~1.42 s of ~1.54–1.58 s)
  and is the host time spent in 64 decode forwards plus synchronisation points. The
  trace top ops are dominated by ~4–5k `cudaLaunchKernel` calls and repeated small
  `aten::mm`/`aten::mul`/`copy_` operations.
- For the **CUDA graph** path, `decode_ms` is only the graph *launch* (7.4 ms over 64
  steps); `sampler.sample` contains the synchronous `argmax(...).tolist()` that waits
  for the graph's GPU work. Therefore **sampling_ms≈216 ms is mostly the graph's GPU
  execution plus one host wait per step, not sampler arithmetic**. Peak graph CPU events
  are `cudaMemcpyAsync` 13.6 ms, `cudaGraphLaunch` 7.0 ms, `cudaLaunchKernel` 0.7 ms;
  the graph's internal kernels are not exposed by the profiler top table.
- With graph, the remaining non-wait wall is scheduler ~30 ms, prefill ~42 ms and
  unaccounted ~32 ms (about 30% of wall). Prefill still pays eager per-layer work
  because the graph is decode-only.
- The instrumented component pass (adds overhead; do not compare its absolute totals
  with the table above) attributes most layer CUDA-event time to `self_attn` and shows
  per-layer totals; for sdpa layer total 182 ms vs triton_paged 129 ms over 4 profiled
  decode steps. Graph replay skips Python hooks by design, so no component table exists
  for the graph path.

Next optimisation should therefore be chosen from this profile: reduce graph-side GPU
work/wait or overlap it, and reduce the ~100 ms non-wait scheduler/prefill/unaccounted
overhead. Do not add more features before that.

## P0.5 follow-up — SDPA prefill fallback and graph timing split

**Commit `19f1e37`**: `TritonPagedAttentionBackend.forward(q_len>1)` now falls back to
the fused SDPA backend instead of eager (decode kernel/graph unchanged). A GPU prefill
parity test was added; `pytest -m gpu` is now **23 passed**. Clean runs at `19f1e37`
(`git_dirty=false`) in `p0_serving_qwen2_triton_paged_graph-2/` and
`p0_serving_qwen2_triton_paged-2/` (5-repeat medians, same workload):

| path | fixed before → after | mixed before → after |
|---|---:|---:|
| triton_paged + graph wall ms | 285.2 → 276.7 | 327.0 → 311.4 |
| triton_paged (no graph) wall ms | 1006.9 → 969.7 | 1036.7 → 977.7 |
| triton_paged (no graph) TTFT ms | 29.9 → 26.1 | 50.7 → 39.0 |
| triton_paged + graph TTFT ms | 33.0 → 27.9 | 52.4 → 40.4 |

This is a small (~3–6%) latency improvement, not a new order of magnitude; the new
run's HF medians also moved (923→815 fixed, 891→850 mixed) so compare absolute numbers
and repeat count, not only ratios.

Graph timing pass (`profile_qwen2_graph_timing/`, 16 decode steps, CUDA events around
graph replay + sampler wrapper):

- `graph_gpu_ms`: **4.219 ms per decode step**
- `sampling_wall_ms`: **3.466 ms per step**
- `sampling_excess_ms`: **-0.753 ms** (negative because part of the graph runs between
  the replay-return and the sampler call; it is not a pure sampler cost)

So the graph's GPU work (~4.2 ms/step) is the dominant remaining decode cost, and the
sampler wait only accounts for the tail after that overlap. Host-only or scheduler-only
changes cannot remove this; the next optimisation must reduce work inside the graph
(projection/MLP GEMM fusion, fewer kernels) or improve prefill. The `graph_gpu_ms` pass
is separate from the earlier accounting table, so do not add the two buckets directly.

## P0.5b follow-up — SDPA prefill, fused QKV/MLP projections

**Commits `19f1e37` + `2500324`** (clean result dirs `git_dirty=false`):

1. `triton_paged` prefill fallback is SDPA instead of eager (GPU parity test added;
   23 GPU tests pass).
2. `Attention` caches a concatenated q/k/v weight and runs one GEMM; `MLP` caches a
   concatenated gate/up weight and runs one GEMM. The original parameters and
   state_dict/HF weight names are unchanged; parameter version/device/dtype
   invalidate the plain-attribute caches. The 19 tests in
   `tests/parity/test_cache_parity.py` + HF Qwen2 parity pass on CPU.
3. Fixed a `ModelRunner` <-> `_DecodeGraph` reference cycle that kept old CUDA graphs
   alive across repeat runs; with three-fused GEMMs, the fifth repeat could otherwise
   fail graph capture. Repeats now succeed cleanly.

Clean Qwen2 serving (batch 8, output 64, 5-repeat medians):

| path | fixed ms | mixed ms |
|---|---:|---:|
| corrected baseline, `16480ad` | 285.2 | 327.0 |
| after SDPA prefill, `19f1e37` | 276.7 | 311.4 |
| after projection fusion, `2500324` | **264.2** | **294.3** |
| HF in the final run | 840.5 | 847.5 |

The final graph path is **3.18x faster than HF fixed / 2.88x faster mixed** in these
runs; graph fixed latency is 7.4% below the original corrected baseline, mixed 10.0%
below it. The final graph timing pass (`profile_qwen2_graph_timing-1/`, 16 decode
steps, CUDA events around replay) measures **3.919 ms/step** GPU work, down from
4.219 ms/step before fusion; sampling wall is 3.199 ms/step, residual -0.720 ms
(overlap). The remaining decode bottleneck is still graph-internal GPU work; the next
step is more kernel/GEMM fusion (e.g. RMSNorm/residual or QKV+RoPE), not host glue.
All numbers are label/config consistent after the backend assertion fix.

## P0.5c follow-up — shared RoPE cos/sin tables

**Commit `c31d0bd`** (clean, `git_dirty=false`): `CausalLMModel.forward` builds
`RoPECache.tables(positions, dtype)` once and every `Attention` layer consumes the
same `[B,S,1,D]` cos/sin tensors. This removes 48 `index_select`+dtype casts per
decode step and replaces the per-layer `int(positions.max())` host check with one per
forward. `RoPECache.apply` remains for direct API compatibility. CPU 262 + HF Qwen2
parity pass; GPU tests 23 pass.

Clean 5-repeat Qwen2 serving (batch 8, output 64, same workload):

| path | fixed ms | mixed ms | ours tok/s fixed/mixed | ours TTFT fixed/mixed |
|---|---:|---:|---:|---:|
| graph before RoPE sharing (`2500324`) | 264.2 | 294.3 | 1938 / 1740 | 28.5 / 40.2 |
| graph with shared RoPE (`c31d0bd`) | **238.4** | **266.8** | **2147 / 1919** | **23.4 / 33.3** |
| HF in the new run | 869.9 | 896.3 | 589 / 571 | 15.6 / 17.5 |

The shared-table change is ~9.4–9.8% lower graph latency and **3.65x / 3.36x faster than
HF** in this run. CUDA-event graph timing improves from 3.919 to **3.619 ms/decode step**;
sampling wall 2.848 ms (residual -0.771 ms from overlap). Non-graph paths also benefit:
SDPA fixed 1054.3 -> 851.7 ms / mixed 1146.0 -> 961.2 ms (now within ~5% of HF), though
HF timings vary run-to-run. This is the current best clean graph result.

## P0.5d follow-up — fused CUDA RMSNorm

**Commit `b6c1168`** (clean, `git_dirty=false`): CUDA tensors use
`torch.nn.functional.rms_norm` in `RMSNorm.forward` (CPU keeps the explicit float32
reference formula for parity). This replaces the pow/mean/rsqrt/cast chain of every
norm with the fused CUDA op; a GPU test checks the fused result against the explicit
fp16 formula inside the declared 4-ulp budget. GPU tests: **24 passed**.

Clean Qwen2 5-repeat serving (batch 8, output 64):

| path | fixed ms | mixed ms | ours tok/s fixed/mixed | TTFT fixed/mixed |
|---|---:|---:|---:|---:|
| graph before RMSNorm (`c31d0bd`) | 238.4 | 266.8 | 2147 / 1919 | 23.4 / 33.3 |
| graph with fused CUDA RMSNorm (`b6c1168`) | **208.8** | **238.1** | **2452 / 2151** | **21.3 / 31.4** |
| HF in the new run | 821.8 | 846.4 | 623 / 605 | 15.2 / 15.0 |

This is **12.4% lower fixed / 10.8% lower mixed** graph latency versus the shared-RoPE
run; the final graph path is **3.94x faster than HF fixed / 3.55x faster mixed**.
CUDA-event graph GPU work drops from 3.619 to **2.895 ms/decode step**; sampling wall
2.470 ms, residual -0.425 ms due overlap. Remaining decode cost is graph-internal GPU
work (~2.9 ms/step); next candidates are RMSNorm+residual or QKV+RoPE fused kernels,
while keeping the fp16/4-ulp parity tests green.

## P0.5e follow-up — fused Triton RoPE application

**Commit `cf4b50b`** (clean, `git_dirty=false`): `RoPECache.apply_tables` dispatches to
a Triton RoPE kernel on CUDA (`kernels/triton_rope.py`), replacing the torch
`cat(-x[half:], x[:half])`/multiply/add chain per q and k per layer with one launch.
The kernel accepts non-contiguous q/k views split from the fused QKV GEMM (the first
version's contiguity guard fell back to torch silently; fixed in `cf4b50b` and now
covered by a non-contiguous GPU parity test). `RoPE.apply`/torch path stays for CPU.
GPU tests: **25 passed**.

Clean Qwen2 5-repeat serving (batch 8, output 64):

| path | fixed ms | mixed ms | ours tok/s fixed/mixed | TTFT fixed/mixed |
|---|---:|---:|---:|---:|
| graph before Triton RoPE (`b6c1168`) | 208.8 | 238.1 | 2452 / 2151 | 21.3 / 31.4 |
| graph with Triton RoPE (`cf4b50b`) | 211.1 | **219.4** | 2426 / 2334 | 21.8 / 31.0 |
| HF in the new run | 1147.0* | 860.4 | 446 / 595 | 21.6 / 15.2 |

\* the fixed HF run is an outlier versus 820–870 ms in adjacent runs; do not
compare that ratio directly. The graph GPU timing is the stable signal: CUDA-event
graph work drops **2.895 → 2.764 ms/decode step** (4.5% lower); fixed latency is flat
within noise, mixed improves ~7.9%. Sampling wall 2.140 ms, residual -0.625 ms
(overlap). Remaining decode cost is graph-internal GPU work; next candidates are
RMSNorm+residual fusion or other elementwise kernel fusion; Triton RoPE itself is
small because the attention kernel still dominates.

## P0.5f follow-up — fused SwiGLU

**Commit `37de22a`** (clean, `git_dirty=false`): the gate/up projection is one
contiguous `[*, 2*intermediate]` tensor. A Triton kernel reads the two halves and
computes `silu(gate)*up` in one launch (`kernels/triton_swiglu.py`), replacing the
SiLU + multiply kernels per layer; CPU / other activations keep the torch path.
A GPU parity test checks fused vs torch inside the 4-ulp fp16 budget. GPU tests: **26
passed**.

Clean Qwen2 5-repeat serving (batch 8, output 64):

| path | fixed ms | mixed ms | ours tok/s fixed/mixed | TTFT fixed/mixed | TPOT fixed/mixed |
|---|---:|---:|---:|---:|---:|
| graph before fused SwiGLU (`cf4b50b`) | 211.1 | 219.4 | 2426 / 2334 | 21.8 / 31.0 | 3.0 / 3.0 |
| graph with fused SwiGLU (`37de22a`) | **188.8** | **215.7** | **2712 / 2374** | **18.4 / 29.1** | **2.7 / 3.0** |
| HF in the new run | 924.0 | 944.1 | 554 / 542 | 16.3 / 16.4 | — |

This is ~10.6% lower fixed latency and ~1.7% lower mixed versus the previous best;
the graph GPU timing is the clearest signal: **2.764 → 2.483 ms/decode step**
(10.2% lower). In this run the graph path is **4.89x faster than HF fixed / 4.38x
faster mixed**. Sampling wall 2.082 ms, residual -0.401 ms (overlap). Next candidates:
fuse residual add into RMSNorm, or fuse other elementwise ops in the graph.

## P1 — corrected measurements

### Triton launch-config sweep (`triton_tuning-1/`)

48 configs x 3 lengths, warmup 20 / repeat 50; all rows `status=ok`, max ulp gap 0.25.

| KV length | best config | best ms | worst ms | worst/best |
|---:|---|---:|---:|---:|
| 128 | BLOCK_N 128, warps 4 | 0.1290 | 0.1352 | 1.05x |
| 1024 | BLOCK_N 64, warps 1 | 0.1300 | 0.1598 | 1.23x |
| 4096 | BLOCK_N 256, warps 4 | 0.1444 | 0.3040 | 2.10x |

### Batch 1/2/4/8 uncached baseline (`p1_batch_kv-1/`, tiny model)

3 repeats, median wall ms; prompt 128 output 16.

| batch | none (full recompute) | cached engine |
|---:|---:|---:|
| 1 | 61.2 | 74.5 |
| 2 | 61.7 | 77.7 |
| 4 | 64.0 | 80.6 |
| 8 | 67.0 | 74.7 |

Cached is slower at every batch on the tiny model; the baseline is now measured, not
inferred.

### Serving repeat-30 distribution (tiny, batch 4, prompt 128, output 32)

| workload | TTFT p50/p95/p99 | TPOT p50/p95/p99 | latency p50/p95/p99 | tok/s p50 |
|---|---:|---:|---:|---:|
| fixed | 4.96 / 6.37 / 8.28 | 3.49 / 5.05 / 5.34 | 113.1 / 162.7 / 171.9 | 1132.8 |
| mixed | 4.47 / 7.89 / 29.69 | 3.91 / 5.77 / 6.28 | 125.6 / 196.5 / 215.3 | 1018.9 |

### Qwen2 BF16 serving (corrected backend sdpa; batch 4, output 32; performance only)

`p1_serving_qwen2_bf16-1/`: fixed ours 543.9 ms / 235.3 tok/s vs HF 663.1 ms / 193.0;
mixed ours 840.8 ms /152.2 vs HF 653.1 ms /196.0. Ours wins fixed but is slower mixed.
No BF16 numerical parity test was added; these are throughput measurements only.

## P2 — corrected measurements (tiny, concurrency 4)

| experiment | latency ms | tok/s | TTFT p50 ms | TPOT p50 ms | steps | preemptions |
|---|---:|---:|---:|---:|---:|---:|
| chunked baseline (large budget, no chunked) | 511.7 | 250.2 | 300.4 | 6.8 | 32 | 0 |
| chunked prefill (budget 256, prompt 2048) | 836.1 | 153.1 | 507.2 | 8.5 | 64 | 0 |
| preemption baseline (full KV pool) | 4026.7 | 1017.2 | 1167.3 | 3.7 | 1024 | 0 |
| preemption enabled (KV pool 0.5x) | 12866.8 | 318.3 | 6561.5 | 4.1 | 3071 | 65 |

Chunked prefill enables the low-budget run but costs 1.63x latency / 39% throughput
versus its unconstrained baseline. Preemption completes under pressure with 65 recompute
evictions and zero starved requests, but costs 3.19x latency versus the ample-KV
baseline. Both remain opt-in capabilities, not default wins.

## Artifacts

- Clean result directories: `results/2026-12-21/` (CSV/config/environment; large Chrome
  traces are kept in the session archive, not committed).
- Full session archive: `/Users/menglinghuan/Documents/deepseek-harness/default-workspace/results_20261221_clean.tar.gz`
- Profiler harness: `benchmarks/profile_serving.py`; config:
  `configs/benchmarks/profile_serving_cuda.yaml`.
- Earlier invalid serving rows and the fix: `docs/experiments/errata-2026-12-17-serving-backend.md`,
  decision 0010.
