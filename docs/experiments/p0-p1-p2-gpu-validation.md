# P0/P1/P2 GPU validation — RTX 4090 D, 2026-12-16

## Environment and scope

- GPU: NVIDIA GeForce RTX 4090 D, 24.5 GB; driver 595.71.05
- Torch 2.15.0+cu132, CUDA 13.2, Triton 3.9.0, Python 3.12.3
- Pure `uv sync --extra dev --extra cuda` environment from `uv.lock`
- Qwen2-0.5B weights were downloaded from ModelScope; the model directory is not committed.
- All raw data are in `results/2026-12-16/`; result directories record `git_commit` and
  `git_dirty` in `environment.json`. The main unified run was clean at `74f00cf`; the
  repeat-5 P0 serving and P2 baseline runs were clean at `1502d07`.
- The GPU test gate (`pytest -m gpu -q`) ran **22 tests, all passed**.
- The first full run exposed a scheduler ordering bug in preemption (preempting a victim
  already placed in the same decode pass); fixed in `74f00cf` with a unit test. The second
  full run of `scripts/run_all_p0_p1_p2.sh` had **all 11 stages rc=0**.

## P0 — synchronization and fused paged decode

### Per-layer paged decode (batch 8, head_dim 64, 14 query / 2 KV heads), p50 ms

`sdpa` reads a dense gather; `triton_paged` walks the block table directly. One layer per
call, CUDA events, warmup 10 / repeat 30 (raw in `p0_paged_decode-1/`).

| KV length | SDPA gather | triton_paged | speedup |
|---:|---:|---:|---:|
| 128 | 0.316 | 0.150 | 2.10x |
| 512 | 0.338 | 0.150 | 2.26x |
| 1024 | 0.327 | 0.169 | 1.94x |
| 2048 | 0.327 | 0.214 | 1.53x |

This is the clear P0 win: at the kernel layer the fused block-table read removes the dense
gather, and the advantage shrinks as sequence length grows (the kernel becomes bandwidth
bound).

### End-to-end Qwen2 serving, 5-repeat medians (`serving-repeat 5`)

Batch 8, output 64; fixed = prompt 256, mixed = mix of short/long prompts (mean prompt
length ~192). Each row uses its own HF run from the same process. Times are wall ms per
batch; TTFT/TPOT in ms; throughput in output tokens/s.

| Workload | backend | ours ms | HF ms | ours tok/s | ours TTFT p50 / p95 | ours TPOT p50 / p95 |
|---|---|---:|---:|---:|---:|---:|
| fixed | sdpa | 1924.2 | 1473.4 | 266.1 | 40.5 / 46.3 | 29.9 / 36.5 |
| fixed | triton_paged | 2009.1 | 1500.9 | 254.8 | 40.6 / 48.3 | 31.2 / 37.8 |
| fixed | triton_paged + CUDA graph | 1756.7 | 1348.1 | 291.4 | 38.0 / 51.8 | 27.3 / 42.1 |
| mixed | sdpa | 1921.0 | 1422.6 | 266.5 | 57.7 / 59.1 | 29.6 / 31.1 |
| mixed | triton_paged | 2001.4 | 1481.4 | 255.8 | 57.6 / 59.5 | 30.9 / 31.1 |
| mixed | triton_paged + CUDA graph | 1826.3 | 1358.0 | 280.3 | 57.8 / 57.9 | 28.1 / 28.6 |

Observations:

- CUDA graph was **4.9–8.7% faster than SDPA** on the same code (`1756.7` vs `1924.2` fixed,
  `1826.3` vs `1921.0` mixed).
- `triton_paged` without a graph was ~4% slower than SDPA end-to-end despite the faster
  kernel; the remaining Python/launch overhead dominates at this model size.
- The engine remains **1.30–1.35x slower than HF** in these runs. This is not a headline
  win; the per-layer kernel result and the serving result measure different things.
- HF/backend run-to-run medians varied by ~10% across separate backend processes; these are
  separate runs, not an interleaved A/B. Treat the 5–9% graph difference as suggestive and
  repeat with interleaving before citing a precise serving gain.
- No same-host pre-P0 code baseline was run; the old 2026-11-19 data is a different GPU
  (RTX 4090 vs 4090 D), so do **not** attribute the difference to sync removal alone.

The sync/mask changes are covered by parity + unit tests, but the serving data do not show
that they were the remaining bottleneck. A profiler pass on this path is the next step.

## P1 — measurement gaps

### Triton launch-config sweep (batch 1, dense decode kernel)

48 configs (BLOCK_N 32/64/128/256 x warps 1/2/4/8, num_stages 2) x 3 sequence lengths,
warmup 20 / repeat 50. Best/worst per sequence (raw `triton_tuning-1/`):

| KV length | best config | best ms | worst ms | worst/best |
|---:|---|---:|---:|---:|
| 128 | BLOCK_N 128, warps 8 | 0.1948 | 0.2191 | 1.12x |
| 1024 | BLOCK_N 64, warps 1 | 0.1946 | 0.2130 | 1.09x |
| 4096 | BLOCK_N 256, warps 4 | 0.1976 | 0.3553 | 1.80x |

All 48 rows were `status=ok`; max `ulp_gap` observed was 0.25, inside the declared 4-ulp
fp16 budget. The config effect is small at short KV lengths and matters at 4096 tokens.

### Batch 1/2/4/8 uncached baseline (tiny model, prompt 128, output 16)

3 repeats per cell; median wall ms (`p1_batch_kv-1/`). `none` recomputes the whole padded
context each step; `cached` is the paged continuous engine. Forward tokens for `none` are
recorded in raw.csv (e.g. 17,344 at batch 8).

| batch | none ms | cached ms |
|---:|---:|---:|
| 1 | 103.2 | 122.3 |
| 2 | 99.9 | 123.2 |
| 4 | 108.2 | 131.8 |
| 8 | 66.4 | 81.3 |

On the tiny model, the cached engine is **slower at every batch size**; GPU work is
parallel enough that full-prefix recomputation beats the per-step Python/scheduler overhead.
This fills the missing baseline; it does not establish that caching is always faster.

### Serving repeat-30 distribution (tiny model, batch 4, prompt 128, output 32)

30 repeats, same config (`p1_serving_repeat30-1/`, raw has all 30 rows + summary rows).

| workload | TTFT p50/p95/p99 ms | TPOT p50/p95/p99 ms | latency p50/p95/p99 ms | tok/s p50 |
|---|---:|---:|---:|---:|
| fixed | 8.61 / 9.82 / 10.08 | 7.34 / 7.90 / 8.27 | 236.6 / 254.9 / 266.0 | 540.9 |
| mixed | 9.16 / 9.96 / 10.16 | 7.73 / 8.51 / 8.64 | 249.1 / 273.4 / 277.5 | 513.8 |

### Qwen2 BF16 serving (batch 4, output 32, single repeat)

`p1_serving_qwen2_bf16-1/`: fixed ours 1477.4 ms (86.6 tok/s) vs HF 1091.0 ms (117.3);
mixed ours 1115.6 ms (114.7 tok/s) vs HF 751.3 ms (170.4). The engine is slower than HF in
both BF16 workloads. This run records **performance only**; BF16 logit parity was not added
as a separate test.

## P2 — chunked prefill and recompute preemption

Both are opt-in scheduler flags, default off. Workload is tiny model, concurrency 4.

| experiment | latency ms | tok/s | TTFT p50 ms | TPOT p50 ms | steps | preemptions | starved |
|---|---:|---:|---:|---:|---:|---:|---:|
| chunked baseline (no chunked, default large budget) | 562.1 | 227.7 | 299.4 | 8.42 | 32 | 0 | 0 |
| chunked prefill (budget 256, prompt 2048) | 1027.8 | 124.5 | 588.3 | 11.27 | 64 | 0 | 0 |

Chunked prefill makes a 2048-token prompt runnable under a 256-token budget (the baseline
requires its larger default budget), but it is **1.83x slower and 45% lower throughput**
than the unconstrained baseline in this test because the prompt is split into 8 chunks.
The comparison is a capability check, not an equal-budget speed comparison.

| experiment | latency ms | tok/s | TTFT p50 ms | steps | preemptions | starved | admission blocked (blocks) |
|---|---:|---:|---:|---:|---:|---:|---:|
| preemption baseline (full pool) | 7854.1 | 521.5 | 2225.8 | 1024 | 0 | 0 | 0 |
| preemption enabled (pool 0.5x) | 20032.4 | 204.5 | 10496.9 | 3071 | 65 | 0 | 323 |

Preemption kept the run alive under KV pressure: 65 recompute evictions, no starved
requests, 3,071 steps vs 1,024 with enough KV. The cost is **~2.55x latency** here because
the victim's prompt and output tokens are regenerated from scratch (recompute, no swap).

## What is established / not established

Established on this hardware: the fused paged decode kernel is 1.53–2.26x faster per-layer
than the SDPA gather path; CUDA graph decode passes the parity test and gives a small
end-to-end improvement in this repeat-5 run; the P1 measurement gaps are filled; chunked
prefill and preemption run correctly under pressure.

Not established: a P0 serving win over HF (still 1.30–1.35x slower); a reliable per-change
attribution of sync removal (no same-host pre-P0 baseline); BF16 numerical parity;
interleaved A/B serving comparison (run-to-run variance ~10%). The next action is profiling
the decode path on this same instance/commit rather than adding more features.
