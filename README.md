# mini-llm-infra

A teaching-grade, single-node LLM inference engine: a correct decoder-only
Transformer, a contiguous **and** a paged KV cache, FCFS continuous batching,
attention backends including fused paged decode, Triton teaching kernels, and a real Qwen2-0.5B
adapter — with a benchmark suite that leaves raw data for every claim.

The project is built around one rule: **every optimisation has a switchable
baseline, a correctness test, and a reproducible measurement.** No number in this
README is written unless it is in `results/` as raw data.

---

**New here?** Read the [project introduction](docs/project-introduction.md) (项目介绍) for the goals, architecture, final numbers and next steps.

## 1. What is implemented

| Area | What exists | Baseline it is compared against |
|---|---|---|
| Model | Llama/Qwen2-style decoder-only Transformer (RMSNorm, RoPE, SwiGLU, GQA) | PyTorch `eager` attention |
| KV cache | contiguous (per-request region) and paged (blocks + block table + slot mapping) | no cache (full recompute) |
| Scheduling | serial, static batching, continuous batching (FCFS), all one scheduler | serial |
| Attention | `eager`, `sdpa`, `triton` (decode, online softmax) | `eager` |
| Real model | Qwen2-0.5B adapter, bit-exact logits vs Hugging Face | HF `Qwen2ForCausalLM` |
| Kernels | Triton: dense decode attention, `triton_paged` direct-block decode, vector add + row softmax + tiled matmul | PyTorch equivalents |
| Benchmarks | KV cache, paged KV, scheduler, attention, serving | see table above |

Everything runs on Mac CPU (and MPS) for development; formal GPU numbers come from a
CUDA host via one bootstrap script.

## 2. Quickstart (Mac, no GPU, no downloads)

```bash
uv sync --extra dev                             # Python 3.12 + deps from uv.lock
uv run pytest -m "not gpu" -q                   # 271 CPU/MPS tests
uv run python examples/generate_tiny.py         # tiny model, greedy generation
```

`uv.lock` is committed, so `uv sync` installs exactly the versions the CI job and the
benchmarks were run with.

> On Apple Silicon `--device auto` picks MPS. For this 0.8 M-parameter model MPS is
> **slower** than CPU (per-op launch overhead dominates — measured in
> `docs/experiments/kv-cache.md`), so pass `--device cpu` for reference numbers.

Real model (≈1 GB download, needs network):

```bash
uv run python scripts/download_model.py --repo Qwen/Qwen2-0.5B
uv run python examples/generate_qwen2.py --model-path models/Qwen2-0.5B \
    --prompt "The capital of France is" --max-new-tokens 24
uv run pytest tests/parity/test_hf_qwen2.py -q
```

## 3. Architecture in one page

```
benchmark driver ──▶ InferenceEngine
                       ├─ Scheduler (FCFS, 3 admission modes) ── BlockAllocator + BlockTable
                       ├─ InputBuilder  (BatchPlan → padded tensors + AttentionMetadata)
                       ├─ ModelRunner   (one forward per plan, prefill and decode separate)
                       └─ Sampler       (greedy / top-k / top-p, per-request generators)
                                              │
                          CausalLMModel ──────┴──── KVCache (contiguous | paged)
                          Embedding                    ▲ write: slot_mapping (valid tokens only)
                          DecoderLayer × L             │ read:  slice (contiguous) or gather (paged)
                            RMSNorm → Attention ───────┘
                            RMSNorm → SwiGLU
                          RMSNorm → LM head
```

Key invariants (fully documented in [docs/architecture.md](docs/architecture.md)):

* `slot = block_id * block_size + position % block_size`
* `AttentionMetadata.kv_lens` is the post-write context length; decode positions are
  absolute (`kv_len - 1`)
* prefill batches are right-padded; `logit_indices` picks the last real token
* the cache is written/read in **one** place (`model/attention.py`), never inside a
  kernel — that is what makes the kernel comparison a single-variable experiment

## 4. Measured results

All numbers below are Mac **CPU** (Apple M5, fp32, tiny model) unless stated. Medians
of 3–5 repeats. Raw data: `results/2026-11-11/`. Full analysis:
[docs/report.md](docs/report.md).

**KV cache** (batch 1, `docs/experiments/kv-cache.md`):

| prompt / output | no cache | contiguous cache | speedup | forward tokens per output token |
|---|---|---|---|---|
| 128 / 32 | 73.3 ms | **22.7 ms** | 3.2× | 143.5 → 5.0 |
| 512 / 128 | 2 131 ms | **157 ms** | 13.6× | 575.5 → 5.0 |
| 2048 / 128 | 20 330 ms | **361 ms** | **56.4×** | 2 112 → 17.0 |

**Paged KV** (same 8 192-slot pool, `docs/experiments/paged-kv.md`):

| policy | max concurrent requests | internal fragmentation |
|---|---|---|
| contiguous reservation (1024 slots/request) | 8 | 60–72% |
| paged, block size 8 | **16** | **0.7%** |
| paged, block size 64 | **16** | 8.0% |

**Scheduling** (8 requests, `docs/experiments/scheduling.md`):

| arrivals | mode | concurrency | tok/s | TTFT P50 |
|---|---|---|---|---|
| all at t=0 | serial | 1 | 984 | 114 ms |
| all at t=0 | static | 4 | **2 450** | 35.7 ms |
| all at t=0 | continuous | 4 | 2 366 | **35.1 ms** |
| Poisson 10 ms | static | 4 | 1 714 | 29.7 ms |
| Poisson 10 ms | continuous | 4 | 1 670 | **25.8 ms** |
| interval 10 ms (mixed) | static | 4 | 546 | 212.9 ms |
| interval 10 ms (mixed) | continuous | 4 | **680** | **72.3 ms** |

Static batching ties continuous batching only when every request has the same shape,
arrives at the same instant and the server is underloaded. On staggered mixed-length
traffic it falls *below serial* (546 vs 550 tok/s, TTFT 213 vs 133 ms) because it cannot
backfill and pays padding; continuous batching reaches 680 tok/s and 72 ms TTFT on the
same trace.

**Attention kernels** (kernel-only, `docs/experiments/attention-backends.md`):
SDPA is 1.4–3.6× faster than eager on CPU and 5.0–6.7× on MPS for prefill, but two
measured small shapes favour eager (512-token decode: 0.044 vs 0.049 ms). Prefill is
compute-bound, decode is bandwidth-bound.

**Serving vs Hugging Face** (identical weights):
on the tiny model HF wins the uniform workload (3 330 vs 2 105 tok/s) and the engine
halves TTFT on mixed lengths (17.8 vs 34.6 ms) at equal throughput
([serving.md](docs/experiments/serving.md)). **On the real Qwen2-0.5B checkpoint the
engine wins both**: 1.04× throughput and 1.64× lower TTFT on uniform prompts, 1.44×
throughput and **2.61× lower TTFT** on mixed lengths
([serving-qwen2.md](docs/experiments/serving-qwen2.md)).

**Parity**: Qwen2-0.5B logits match Hugging Face exactly — `max |Δlogit| = 0.0`
(fp32, CPU); greedy tokens identical over 16 steps
([docs/experiments/hf-parity.md](docs/experiments/hf-parity.md)).

**On the GPU (RTX 4090, fp16, `results/2026-11-19/`)** the bottleneck moves, and so do
the conclusions:

| experiment | CPU result | GPU result | why it differs |
|---|---|---|---|
| KV cache | 3.2×–56.4× | **1.15×–1.95×** | GPU TPOT is ~4 ms/token regardless → per-step overhead caps single-stream at ~250 tok/s, so removed arithmetic was never the bottleneck |
| Attention | SDPA 1.4–3.6× | SDPA prefill **2.9–7.1×** | larger benefit as the O(n²) term grows |
| Triton decode kernel | unmeasurable on macOS | **0.110 ms vs eager 0.163 ms (1.5×)**, 12% slower than SDPA 0.095 ms | first real hardware data for the teaching kernel |
| Scheduling | 2.4× at conc 4 | **12.2× at conc 8**, TTFT 1 271 → 7.2 ms | one step serves 8 sequences for ~the same overhead |

Full GPU dataset: `results/2026-11-19/` (attention, kv_cache, paged_kv, scheduler,
serving, serving_qwen2_cuda), fingerprint: RTX 4090, driver 595.58.03, torch 2.15.0+cu132,
CUDA 13.2, Triton 3.9.0.

> **Historical serving caveat (errata 2026-12-17):** the 2026-11-19 GPU serving rows
> labelled SDPA actually ran eager attention because `bench_serving` did not rebuild the
> model with the requested backend. They are not valid evidence for the old "HF 1.91x
> faster" claim. Core attention/KV/scheduler GPU experiments are unaffected. See
> [errata](docs/experiments/errata-2026-12-17-serving-backend.md). The corrected,
> clean 2026-12-21 results are below.

**Corrected P0/P1/P2 GPU validation (2026-12-21, RTX 4090 D)**: after fixing the
serving backend-selection bug, the engine with `triton_paged + CUDA graph` is **3.24x
faster than HF on fixed (285.2 vs 923.1 ms) and 2.73x faster on mixed (327.0 vs 891.4 ms)**
at batch 8/output 64 (5-repeat medians). SDPA and triton_paged without a graph are still
1.15–1.36x slower than HF; the graph is what moves end-to-end. The fused paged decode
kernel itself is 1.26–1.73x faster per layer than SDPA gather in this run. See
[`docs/experiments/p0-p1-p2-gpu-validation-2026-12-21.md`](docs/experiments/p0-p1-p2-gpu-validation-2026-12-21.md)
and `results/2026-12-21/`. The 2026-12-16 serving rows remain invalid; see the errata.

**P0.5f follow-up (`19f1e37`, `2500324`, `c31d0bd`, `b6c1168`, `cf4b50b`, `37de22a`)**:
`triton_paged` prefill uses SDPA; q/k/v and gate/up weights are fused GEMMs; RoPE
tables are shared and RoPE application uses a strided Triton kernel; CUDA RMSNorm uses
fused `F.rms_norm`; SwiGLU (`silu(gate)*up`) is a fused Triton kernel; graph-state
reference cycle is fixed. Final clean 5-repeat Qwen2 serving: graph fixed **188.8 ms**
(4.89x faster than HF 924.0), mixed **215.7 ms** (4.38x faster than HF 944.1); graph
GPU work is **2.483 ms/decode step** by CUDA-event timing. GPU tests: 26 passed at the validated commit. The opt-in `ModelConfig.fused_add_rmsnorm`
path was GPU-validated on 2026-12-23 (27 GPU tests pass): same-run fixed 194.4→191.0 ms,
mixed 220.8→218.6 ms (~1–2%, within noise; graph GPU 2.366→2.357 ms/step). It remains
**off by default** because the gain is small. See
[`docs/experiments/fused-add-rmsnorm-gpu-2026-12-23.md`](docs/experiments/fused-add-rmsnorm-gpu-2026-12-23.md).

**Prefix cache (opt-in, 2026-12-23)**: block-level shared prompt cache with refcounted blocks and LRU eviction. Corrected shared-prefix GPU benchmark (Qwen2-0.5B, 8 requests, fair block pool) reduced TTFT 18.8 → 17.0 ms at 256 shared tokens and 32.6 → 17.3 ms at 512 shared tokens (fp16, 3–5 repeats); wall moved 152.7 → 151.3 ms and 178.7 → 164.6 ms. At 128 shared tokens it is slower (TTFT +29%). fp32 token parity passes; fp16 may diverge across prefill shapes. Earlier 12-23 157.5→16.7 ms numbers were invalidated by a too-small baseline block pool. See [prefix cache GPU report](docs/experiments/prefix-cache-gpu-2026-12-24.md).

## 5. Reproduce

```bash
# CPU (Mac) — the numbers in section 4 labelled "CPU"
uv run python benchmarks/bench_kv_cache.py --device cpu --repeat 3 \
    --prompt-lens 128,512,1024,2048 --output-lens 32,128
uv run python benchmarks/bench_paged_kv.py --device cpu
uv run python benchmarks/bench_attention.py --device cpu --repeat 5
uv run python benchmarks/bench_scheduler.py --device cpu --concurrency 1,4
uv run python benchmarks/bench_serving.py --device cpu --num-requests 4 --prompt-len 128 --output-len 32

# or via config files
uv run python scripts/run_benchmark.py --config configs/benchmarks/kv_cache_cpu.yaml
```

Each run writes `results/<date>/<experiment>/{config.yaml,environment.json,raw.csv,summary.csv,notes.md}`.

## 6. Cloud GPU runbook

```bash
# on a fresh Linux + NVIDIA instance (AutoDL or any CUDA host)
git clone <this repo> && cd mini-llm-infra
bash scripts/bootstrap_autodl.sh --with-model             # uv + deps + fingerprint + CPU & GPU tests
bash scripts/bootstrap_autodl.sh --mirror cn --with-model  # same, behind the GFW
REPEAT=30 bash scripts/run_gpu_benchmarks.sh              # all five experiments
```

`--setup-only` installs without touching the GPU (for the platform's CPU-only "no card"
mode), and `--dry-run` prints the plan without changing anything.

`bootstrap_autodl.sh` is idempotent and refuses to run without `nvidia-smi`, so it
cannot silently produce fake CUDA numbers on a CPU box. It runs
`scripts/preflight_gpu.py --require-cuda` before the test suites: GPU visible,
benchmarks dispatch, GPU tests collect, shell scripts parse, disk free. The same
preflight runs on a laptop (`--skip-tests`) as part of the CPU suite. See
[docs/benchmark_methodology.md](docs/benchmark_methodology.md) §7 for the sync
checklist.

## 7. Testing

| Layer | Command | Where it runs |
|---|---|---|
| Unit (config, RoPE, allocator, block table, cache, sampling, scheduler) | `pytest -m "not gpu"` | Mac CPU |
| Integration (model causality, engine lifecycle, MPS smoke) | same | Mac CPU / MPS |
| Parity (uncached vs cached, contiguous vs paged, batched vs serial) | same | Mac CPU |
| Parity vs Hugging Face (Qwen2-0.5B, real weights) | `pytest tests/parity/test_hf_qwen2.py` | Mac CPU (needs the checkpoint) |
| GPU (fp16, SDPA, Triton, CUDA engine) | `pytest -m gpu` | CUDA host only |

## 8. Honest limitations

* The CPU/MPS experiments use a 0.8M-parameter random-weight model; host overhead
  dominates, so only **relative** comparisons are claimed.
* Prefill batches are right-padded → wasted FLOPs on mixed lengths (measured).
* Paged reads gather before attention in the default path; the optional
  `triton_paged` backend reads blocks directly in decode (prefill still gathers).
* No preemption: a KV-starved request stalls and eventually raises.
* The Triton kernel covers decode only; prefill falls back to eager and is counted.
* vLLM/SGLang are **not** compared against; only Hugging Face is.
* See [docs/roadmap.md](docs/roadmap.md) for the full exclusion list.

## 9. Layout

```
src/mini_llm_infra/{config,engine,request,sampling,generation}.py
src/mini_llm_infra/model/{rope,layers,attention,transformer,metadata}.py + adapters/
src/mini_llm_infra/cache/{base,contiguous,paged,allocator,block_table}.py
src/mini_llm_infra/kernels/{eager_attention,sdpa_attention,triton_attention,triton_basics}.py
src/mini_llm_infra/scheduler/{base,continuous}.py
src/mini_llm_infra/runner/{input_builder,model_runner}.py
benchmarks/  scripts/  configs/  tests/{unit,integration,parity,gpu}/  docs/  results/
```

## 10. License

MIT. No model weights are distributed with this repository.
