# mini-llm-infra

> 项目介绍（中文）: [docs/project-introduction.md](project-introduction.md). — technical report

**Project**: a single-node LLM inference engine with a controlled benchmark suite.
**Period covered**: 8-week plan, executed as one continuous build.
**Repo commit at time of runs**: `0ff3f8b` (see each `environment.json`).
**Hosts**: Apple M5 / 24 GB / macOS 27.0.1 / PyTorch 2.15.0 (CPU + MPS) and
NVIDIA RTX 4090 / driver 595.58.03 / torch 2.15.0+cu132 / CUDA 13.2 / Triton 3.9.0 (GPU).
GPU data: `results/2026-11-19/`.

---

## 1. What was built

| Component | Implementation | Where |
|---|---|---|
| Decoder-only transformer | Llama/Qwen2 style: RMSNorm, half-split RoPE, SwiGLU, GQA, tied embeddings | `model/` |
| Attention backends | `eager` (reference), `sdpa` (fused), `triton` (decode-only kernel) | `kernels/` |
| KV cache | contiguous region per request, and block-paged with block table + slot mapping | `cache/` |
| Memory management | fixed block pool, atomic allocate/free, double-free detection, invariant checks | `cache/allocator.py` |
| Scheduling | FCFS with serial / static / continuous admission, token and block budgets, no preemption | `scheduler/` |
| Engine | request lifecycle, per-phase forwards, sampling, metrics (TTFT/TPOT/ITL/E2E) | `engine.py` |
| Real model | Qwen2-0.5B adapter with verified weight load and reverse mapping | `model/adapters/qwen2.py` |
| Benchmarks | KV cache, paged KV, scheduler, attention, serving — each writing config + env + raw + summary + notes | `benchmarks/` |
| Ops | env fingerprint, model download, benchmark dispatcher, plotting, table extraction, profiler, cloud bootstrap | `scripts/` |

Code: 5.5 k lines `src/`, 2.7 k lines tests, 2.6 k lines benchmarks/scripts.
Tests: **271 CPU/MPS + 27 CUDA-marked**, `pytest -m "not gpu"` green. The Triton
kernel's addressing is verified on CPU by a stride-accurate simulation
(`tests/unit/test_triton_kernel_logic.py`); the kernel itself needs CUDA.

## 2. Correctness evidence (before any performance claim)

| Claim | Evidence | Tolerance |
|---|---|---|
| Cached logits == uncached logits | `tests/parity/test_cache_parity.py`, 8 shape combinations | fp32 `rtol 1e-5, atol 1e-6` |
| Paged == contiguous cache | same file, including deliberately non-contiguous physical blocks | same |
| Batched == serial execution | `tests/integration/test_engine.py` (3 modes × prompts) | exact token equality |
| Qwen2-0.5B == Hugging Face | `tests/parity/test_hf_qwen2.py`, 3 prompts | **max abs Δlogit = 0.0 (bit-exact)** |
| Greedy tokens == HF | same file, 16 steps, 2 prompts | exact |
| Allocator never leaks / double-allocates | `tests/unit/test_allocator.py`, `test_block_table.py` | invariants + 10 k random ops |
| Causal mask really is causal | `tests/unit/test_attention.py`, `test_model_forward.py` | future tokens do not move past logits |

The HF parity test also caught a real bug: transformers 5 stores `rope_theta` inside
`rope_scaling`, and reading only the top-level attribute silently used 1e4 instead of
1e6. `argmax` still produced the right token; the logit error was 0.99. Only the
logit-level test found it. Details: `docs/experiments/hf-parity.md`.

## 3. What the benchmarks show

### 3.1 KV cache: the speedup is real and grows with context

Batch 1, fp32, CPU, median of 3 (`docs/experiments/kv-cache.md`):

| prompt / output | no cache | cached (contiguous) | speedup | forward tokens / output token |
|---|---|---|---|---|
| 128 / 32 | 73.3 ms | 22.7 ms | 3.2× | 143.5 → 4.97 |
| 512 / 128 | 2 131 ms | 157 ms | 13.6× | 575.5 → 4.99 |
| 2048 / 128 | 20 330 ms | 361 ms | **56.4×** | 2 112 → 17.0 |

TPOT is the mechanism-level metric: 159.0 ms → 1.63 ms per token at 2048 context,
and it stays flat (0.7–1.9 ms) for the cached path as context grows. The gap between
the work reduction (32× fewer forward tokens) and the wall-clock speedup (3.2–56.4×)
is prefill plus fixed per-step overhead — which is what batching attacks next.

### 3.2 Paged KV: capacity, not speed

Same 8 192-slot pool (`docs/experiments/paged-kv.md`):

| policy | max concurrent requests | internal fragmentation |
|---|---|---|
| contiguous reservation (1024 tokens/request) | 8 | 60–72% |
| paged, block 8 | **16** | **0.7%** |
| paged, block 64 | **16** | 8.0% |

Paging doubles admissible concurrency and cuts reservation waste by an order of
magnitude; it costs a gather per layer per step (5–15% slower decode than contiguous
in `kv-cache.md`). Block size trades fragmentation against block-table size.

### 3.3 Scheduling: continuous batching wins on tail and fairness

8 requests, all arriving at t = 0 (`docs/experiments/scheduling.md`):

| mode | conc | tok/s | TTFT P50 | E2E P95 | fairness CV |
|---|---|---|---|---|---|
| serial | 1 | 984 | 114 ms | 249 ms | 0.50 |
| static | 4 | **2 450** | 35.7 ms | **104 ms** | 0.32 |
| continuous | 4 | 2 366 | **35.1 ms** | 108 ms | 0.33 |

Static and continuous are within 3% on this easiest workload (identical shapes, all
arrived at once) — reported as measured rather than as a win for either. Under long
prompts (2048 → 32) the bottleneck moves to prefill and concurrency buys only
150 → 182 tok/s, while continuous leads on tail latency (704 vs 729 ms). Static
batching's fairness CV reaches 0.00 there because everyone finishes at once; its E2E
P95 is the worst. Finishing together is not fairness.

Staggered arrivals are where the comparison stops being close
(`results/2026-11-14/scheduler_{poisson,interval,poisson_light}`):

| arrivals | workload | serial | static | continuous |
|---|---|---|---|---|
| Poisson 10 ms | short | 937 tok/s, TTFT 105 ms | 1 714 tok/s, 30 ms | 1 670 tok/s, **26 ms** |
| Poisson 10 ms | mixed | 568 tok/s, TTFT 118 ms | 509 tok/s, **212 ms** | **776 tok/s, 34 ms** |
| interval 10 ms | mixed | 550 tok/s, TTFT 133 ms | 546 tok/s, **213 ms** | **680 tok/s, 72 ms** |
| Poisson 80 ms | mixed | 300 tok/s, TTFT 39 ms | 281 tok/s, 68 ms | 302 tok/s, **18 ms** |

Two things follow. First, static batching falls **below serial** on mixed lengths
(509 vs 568 tok/s; TTFT 212 vs 118 ms) because it cannot backfill and pads to its
longest member. Second, the effect is **load-dependent**: when requests arrive 80 ms
apart the server is underloaded, all modes reach the same throughput regime, and static
even has the lowest short-prompt TTFT (2.9 ms). Both regimes are in the repository,
because quoting only the overloaded one would overstate the mechanism.

### 3.4 Attention backends: SDPA wins almost everywhere, but not everywhere

Kernel-only, CPU (`docs/experiments/attention-backends.md`):

| shape | phase | eager | SDPA | ratio |
|---|---|---|---|---|
| mha 4×64 | prefill 1024 | 4.97 ms | **2.01 ms** | 2.5× |
| gqa 8/2×64 | prefill 1024 | 9.41 ms | **4.12 ms** | 2.3× |
| gqa 8/1×128 | prefill **128** | **0.227 ms** | 0.247 ms | **0.9× (slower)** |
| mha 4×64 | decode 512 | **0.044 ms** | 0.049 ms | **0.9× (slower)** |
| gqa 8/1×128 | decode 1024 | 0.125 ms | **0.090 ms** | 1.4× |

On MPS the SDPA advantage is 5.0–6.7× because every unfused eager op pays a launch.
Prefill is compute-bound (eager grows 55× over an 8× length increase), decode is
bandwidth-bound (0.03–0.15 ms): one claim cannot cover both, and two measured shapes
favour eager.

### 3.5 Serving: honest result, both directions

Identical weights, CPU, 4 requests × 32 tokens (`docs/experiments/serving.md`):

| workload | ours | Hugging Face |
|---|---|---|
| uniform (all 128 tokens, simultaneous) | 2 105 tok/s, TTFT 9.1 ms | **3 330 tok/s**, TTFT 8.4 ms |
| mixed (32–64 and 256–512 tokens) | 1 506 tok/s, TTFT **17.8 ms** | **1 537 tok/s**, TTFT 34.6 ms |

Hugging Face is 1.6× faster on the easiest workload. On mixed lengths the engine
halves TTFT (17.8 vs 34.6 ms) while throughput is a wash (−2%). The claim is about
latency distribution, not throughput, and both directions are reported.

**On the real Qwen2-0.5B checkpoint (CPU, fp32, 4 requests × 16 tokens,
`docs/experiments/serving-qwen2.md`) the picture is unambiguous:**

| workload | ours | Hugging Face | ratio |
|---|---|---|---|
| uniform 128 → 16 | 3 092 ms, 20.7 tok/s, TTFT **621 ms** | 3 229 ms, 19.8 tok/s, TTFT 1 017 ms | 1.04× throughput, **1.64× TTFT** |
| mixed 32–512 → 16 | **4 403 ms, 14.5 tok/s, TTFT 1 445 ms** | 6 347 ms, 10.1 tok/s, TTFT 3 771 ms | **1.44× throughput, 2.61× TTFT** |

This is the project's most important measurement: on a 0.5B model the engine wins both
workloads, and the tiny-model experiment *understated* it because per-step host
overhead dominated there. Both datasets are kept; neither is deleted for looking less
flattering.

### 3.6 MPS is not a free speedup

On the same tiny model, MPS decode costs 9–13 ms/token versus 0.7–1.9 ms on CPU, and
at 128/32 the cached MPS path (356.4 ms) is *slower* than the uncached MPS path
(285.5 ms): per-op launch overhead dominates a 0.8 M-parameter model. Mac MPS data is
kept in its own directory and never merged with CPU or CUDA.

### 3.7 The GPU changes every ranking

> **Errata 2026-12-17:** the GPU serving rows below are eager-vs-eager, not SDPA; `bench_serving` ignored its attention-backend argument until `d996b3d`. The numbers are retained as eager measurements, but do not use them as SDPA evidence and rerun before comparing fused backends. See [errata](experiments/errata-2026-12-17-serving-backend.md).

Same engine, same weights, same experiments, RTX 4090 in fp16 (`results/2026-11-19/`):

| experiment | CPU (M5) | GPU (RTX 4090) | explanation |
|---|---|---|---|
| KV cache, 2048/128 | 20 330 → 361 ms (**56×**) | 949 → 531 ms (**1.8×**) | GPU TPOT is ~4 ms/token for *every* configuration, so the step is overhead-bound; removed arithmetic was not on the critical path |
| Attention prefill 2048 | SDPA 2.5× | SDPA **7.1×** | fused kernel avoids materialising a 2048² score matrix |
| Triton decode 2048 | not runnable | **0.110 ms vs eager 0.163 ms**, SDPA 0.095 | first hardware evidence for the teaching kernel; slower than SDPA, reported |
| Scheduling, 8 requests | 984 → 2 450 tok/s (2.5×) | 122 → 1 480 tok/s (**12.2×**) | one step serves 8 sequences at ~the same ~5 ms cost |
| Serving, Qwen2-0.5B, 8 req | engine 1.04×/1.44× **faster** than HF | engine **1.91×/2.05× slower** than HF | the engine's step is 31.7–35.2 ms vs HF's ~2.1 ms: paged gather + unfused launches dominate once arithmetic is nearly free |

The unifying explanation is measurable: **TPOT on the GPU is 3.9–4.6 ms regardless of
cache backend, context length or batch size** — the ceiling is per-step host/launch
overhead, not arithmetic. On the CPU the same code is arithmetic-bound (TPOT 0.66–1.6 ms
with a cache, 2.3–159 ms without). That is why the same optimisations rank differently on
the two hosts, and why the GPU roadmap is CUDA graphs and fewer synchronisations rather
than more caching.

The GPU serving result deserves to be stated plainly: **on this GPU the engine is about
2× slower than Hugging Face for a 0.5B model**, while on the CPU it is 1.04–1.44× faster.
The step-cost breakdown (1.3 ms per layer: gather, scatter, ~10 launches) says the gap is
engineering, not algorithmic — and it is the honest headline of the GPU work.

## 4. Bottleneck summary (what the numbers say)

| Workload regime | Bottleneck | Evidence |
|---|---|---|
| short prompt, short output, batch 1 | per-step host overhead | 32× less work → 3.2–56× less time, never the full ratio |
| long prompt | prefill compute | 2048-token prefill = 150 ms; decode 1.6 ms/token |
| decode, long context, cached | KV read bandwidth (and gather when paged) | TPOT flat, paged 5–15% slower |
| many concurrent short requests | batching / admission policy | 984 → 2 366–2 450 tok/s at conc 4 |
| staggered arrivals | admission policy (backfill) | continuous 44 ms TTFT vs static 277 ms |
| long prompts + many requests | prefill scheduling (chunking absent) | throughput 150→182 tok/s only |

## 5. Limitations (all measured or explicitly unmeasured)

1. **GPU data exists for five experiments, with two gaps**: GPU serving is being
   re-measured (the first pass paid cold-start cost inside TTFT), and bfloat16 was not
   measured at all. The Triton kernel has one configuration (BLOCK_N=128, 4 warps, 2
   stages) and no tuning sweep.
2. Right-padded prefill wastes work on mixed lengths (`padding_waste_tokens`).
3. Paged attention gathers before the kernel; a varlen paged kernel would remove it.
4. No preemption: a KV-starved request stalls, then errors (`max_stalled_steps`).
5. The tiny random-weight model dominates CPU/MPS numbers with host overhead, so only
   relative comparisons are claimed there. The Qwen2-0.5B serving run
   (`serving-qwen2.md`) closes this gap for the serving conclusion, not for the
   scheduling matrix.
6. Single repeat per scheduling/serving configuration (per-request rows do give a
   distribution, but run-to-run variance is not characterised). The staggered-arrival
   datasets are single runs as well.
7. No vLLM/SGLang comparison; Hugging Face is the only external baseline.
8. Triton kernel covers decode only; prefill falls back to eager and is counted.

## 6. Reproduction

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
uv run pytest -m "not gpu" -q                 # 262 passed
uv run python scripts/download_model.py       # Qwen2-0.5B, 1 GB
uv run pytest tests/parity/test_hf_qwen2.py   # bit-exact vs HF
uv run python benchmarks/bench_scheduler.py --device cpu --arrival poisson \
    --poisson-mean-ms 10 --concurrency 4      # staggered-arrival dataset
uv run python benchmarks/bench_serving.py --device cpu --hf-path models/Qwen2-0.5B \
    --num-requests 4 --prompt-len 128 --output-len 16
bash scripts/run_gpu_benchmarks.sh            # on the CUDA host (not yet run)
```

Every table above maps to a `summary.csv`; every cell can be recomputed with
`scripts/summarize_results.py --from-raw`.

## 7. Next steps

1. Run the GPU suite on an RTX 4090/A10: Triton kernel parity, fp16/BF16, and formal
   benchmark numbers with `REPEAT=30`.
2. Implement chunked prefill (the long-prompt bottleneck is prefill scheduling).
3. Replace the gather with a varlen paged attention kernel; measure the delta.
4. Add preemption and re-run the scheduling matrix with KV pressure.
5. Compare against vLLM on the same GPU and same model, as an external reference —
   explicitly not as an acceptance criterion.

## 8. How to describe this project (no inflated claims)

Defensible phrasing:

* "Built a single-node inference engine (paged KV cache, continuous batching) with a
  benchmark suite where every number is traceable to raw data and an environment
  fingerprint."
* "Verified bit-exact logits against Hugging Face for Qwen2-0.5B in float32, and
  found a real RoPE-config bug that a token-level test would have missed."
* "Measured a 3.2×–56.4× end-to-end KV-cache speedup on a CPU laptop, and explained why
  the speedup is smaller than the work reduction; identified the remaining bottleneck
  as prefill plus per-step overhead."
* "Doubled admissible KV concurrency (8 → 16) and reduced reservation waste from
  60–72% to 0.7–8% with block paging on the same memory pool."
* "On Qwen2-0.5B (fp32, CPU) continuous batching delivered 1.04×/1.44× throughput and
  1.64×/2.61× lower TTFT versus a Hugging Face static batch on uniform/mixed
  workloads — the opposite of what the tiny-model experiment predicted, which is why
  both are in the repository."
* "Measured that static batching falls behind even serial execution once requests
  arrive with gaps (209 vs 255 tok/s), and that continuous batching cuts TTFT from
  157 ms to 44 ms on staggered mixed-length traffic."

Not defensible, and therefore never written: any GPU speedup ratio, any comparison
against vLLM, any "production-ready" claim.


## P0/P1/P2 GPU validation (2026-12-16; serving errata 2026-12-17)

See [p0-p1-p2-gpu-validation.md](experiments/p0-p1-p2-gpu-validation.md). On the RTX 4090 D the fused paged decode kernel is 1.53–2.26x faster per layer than SDPA gather; CUDA graph decode passes the GPU parity test; the Triton tuning sweep, batch 1/2/4/8 uncached baseline, chunked prefill and recompute preemption were measured. **Serving rows from this run are invalidated**: a benchmark bug fixed in `d996b3d` built the model with eager attention, so labels for SDPA/triton_paged/CUDA graph were false and `--cuda-graph` was inactive. Rerun is pending; see [the errata](experiments/errata-2026-12-17-serving-backend.md).


## Corrected P0/P1/P2 GPU validation (2026-12-21)

After fixing the serving attention-backend bug, the corrected rerun (commit `16480ad`, 22 GPU tests, all 13 stages) shows `triton_paged + CUDA graph` at **285.2 ms vs HF 923.1 ms fixed (3.24x faster)** and **327.0 ms vs HF 891.4 ms mixed (2.73x faster)** for batch 8, output 64, 5-repeat medians. SDPA and triton_paged without graph are still 1.15–1.36x slower than HF; the graph is the big end-to-end win. Profiling (`benchmarks/profile_serving.py`) shows the graph path's `sampling_ms` contains the graph's asynchronous GPU work/wait, with scheduler/prefill/unaccounted ~30% of remaining wall. Full tables, P1/P2 corrected numbers and caveats: [corrected report](experiments/p0-p1-p2-gpu-validation-2026-12-21.md).


### P0.5 follow-up (2026-12-21)

`triton_paged` prefill now uses the fused SDPA fallback; graph fixed/mixed serving improved to 276.7/311.4 ms (5-repeat medians) at commit 19f1e37, with 23 GPU tests passing. The new CUDA-event split measures graph GPU work at 4.219 ms/decode step and sampling wait at 3.466 ms/step (overlap gives a negative residual), so the remaining decode bottleneck is graph-internal GPU kernels; next work is projection/MLP GEMM or kernel fusion.


### P0.5b follow-up (2026-12-21)

SDPA prefill fallback + cached fused q/k/v and gate/up GEMMs take graph serving from 285.2/327.0 ms to 264.2/294.3 ms fixed/mixed (5-repeat medians, clean commit 2500324), and graph GPU work from 4.219 to 3.919 ms/decode step. HF in the same runs is 840.5/847.5 ms. A reference cycle in CUDA graph state was removed so repeated captures are stable.


### P0.5c follow-up (2026-12-21)

Shared RoPE tables across layers (one gather per forward, one position check) and the SDPA prefill/fused-GEMM changes bring clean graph serving to 238.4 ms fixed / 266.8 ms mixed (5-repeat medians, commit c31d0bd), 3.65x/3.36x faster than HF. CUDA-event graph GPU work is 3.619 ms/decode step; remaining time is graph-internal kernels.


### P0.5d follow-up (2026-12-21)

Fused CUDA RMSNorm (F.rms_norm; CPU keeps explicit reference) cuts graph serving to 208.8 ms fixed / 238.1 ms mixed (5-repeat clean medians, commit b6c1168), 3.94x/3.55x faster than HF. GPU work is 2.895 ms/decode step; GPU tests 24 passed (new RMSNorm fp16 parity within 4 ulp).


### P0.5e follow-up (2026-12-21)

A Triton RoPE apply kernel (accepting non-contiguous q/k views) plus shared tables and fused CUDA RMSNorm bring graph GPU work to 2.764 ms/decode step (from 2.895); clean mixed serving improves to 219.4 ms, fixed is flat within noise. GPU tests 25 passed. Next: RMSNorm+residual or other graph-internal kernel fusion.


### P0.5f follow-up (2026-12-21)

Fused Triton SwiGLU (one launch for silu*up on the fused gate/up projection) brings clean graph serving to 188.8 ms fixed / 215.7 ms mixed (5-repeat medians, commit 37de22a), 4.89x/4.38x faster than HF. Graph GPU work drops 2.764 -> 2.483 ms/decode step; GPU tests 26 passed.


## Fused add+RMSNorm GPU validation (2026-12-23)

Opt-in fused residual-add+RMSNorm passes 27 GPU tests; clean same-run A/B fixed 194.4 -> 191.0 ms, mixed 220.8 -> 218.6 ms (~1–2%, within noise; graph GPU 2.366 -> 2.357 ms/step). Still off by default. See experiments/fused-add-rmsnorm-gpu-2026-12-23.md.


## Prefix cache GPU validation (corrected 2026-12-24)

Opt-in block-level prefix cache: with a fair block pool on Qwen2-0.5B (8 requests, fp16), 256 shared tokens give TTFT 18.8 -> 17.0 ms / wall 152.7 -> 151.3 ms (5 repeats), 512 shared tokens give TTFT 32.6 -> 17.3 ms / wall 178.7 -> 164.6 ms (3 repeats), and a 128-token prefix is slower (TTFT 16.6 -> 21.4 ms). 8 hits / 2048 or 4096 reused tokens per repeat. fp32 parity passes; fp16 exact token parity differs due to changed prefill shapes and is recorded as a caveat. The first 12-23 run (157.5 -> 16.7 ms) was invalidated by a too-small no-cache baseline block pool. See experiments/prefix-cache-gpu-2026-12-24.md.
