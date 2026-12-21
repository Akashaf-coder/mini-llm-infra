# P0/P1/P2 GPU validation — RTX 4090 D, 2026-12-16

> **Superseded for serving:** the corrected clean rerun is in
> [p0-p1-p2-gpu-validation-2026-12-21.md](p0-p1-p2-gpu-validation-2026-12-21.md).
> The serving rows below were produced with eager attention and are retained only as errata.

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

### End-to-end Qwen2 serving — INVALIDATED, rerun required

The 2026-12-16 serving rows labelled `sdpa`, `triton_paged` and `triton_paged_graph` were
produced with an **eager** attention backend. `bench_serving.py` built the engine model with
eager attention and passed `attention_backend` to `InferenceEngine.from_config` only
afterwards; `from_config` does not replace an already-built model. `--cuda-graph` was
silently inactive for the same reason (`ModelRunner._graph_available` requires
`triton_paged`).

Fixed in `d996b3d`: the backend is chosen before the model is built, `load_checkpoint`
passes it through, and an assertion fails if the built backend does not match. The fix is
covered by a CPU smoke run; the affected serving rows above are **not evidence for SDPA or
CUDA-graph performance** and must be rerun on the GPU before quoting any number. This also
invalidates the 2026-11-19 GPU serving rows labelled SDPA; see
`docs/experiments/errata-2026-12-17-serving-backend.md`.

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

### Serving repeat-30 and BF16 serving — INVALIDATED, rerun required

Both `p1_serving_repeat30-1/` and `p1_serving_qwen2_bf16-1/` used `bench_serving.py` before
the backend-selection fix, so their rows labelled `sdpa` actually ran eager attention.
The repeat-30 pipeline itself produced 30 rows plus summaries, but the numbers cannot be
used as an SDPA distribution and the BF16 comparison is not an SDPA comparison. Rerun both
after `d996b3d`; the CPU/MPS repeat logic and the profiler are tested, but GPU numbers are
pending.

Valid P1 results in the meantime: the Triton launch sweep and the batch 1/2/4/8 uncached
baseline (their model construction passes the backend directly and is unaffected).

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
than the SDPA gather path; CUDA graph decode passes the parity test (GPU test, not serving
benchmark); the Triton sweep and batch uncached baseline are valid; chunked prefill and
preemption run correctly under pressure.

**Not established:** any valid end-to-end effect of SDPA, `triton_paged` or CUDA graph on
serving — all 2026-12-16 serving rows were eager due to the backend-selection bug fixed in
`d996b3d`; a P0 serving win over HF; per-change attribution of sync removal (no same-host
pre-P0 baseline); BF16 numerical parity. The next action is to rerun the corrected serving
measurements, then use `benchmarks/profile_serving.py` to locate the real bottleneck.


## Next diagnostic

`benchmarks/profile_serving.py` (CPU smoke-tested, not yet run on the GPU) captures:
engine accounting over a full workload; `torch.profiler` decode-step top CPU/CUDA ops,
Python functions and a Chrome trace; and per-module CUDA-event totals for each layer,
attention/MLP and projections. It builds the model with the requested backend and
asserts the backend name. Run it after the corrected serving rerun; use the resulting
component table to choose the next optimisation rather than guessing.
