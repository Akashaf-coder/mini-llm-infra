# mini-llm-infra

A teaching-grade, single-node LLM inference engine: a correct decoder-only
Transformer, a contiguous **and** a paged KV cache, FCFS continuous batching,
three attention backends, a Triton teaching kernel, and a real Qwen2-0.5B
adapter — with a benchmark suite that leaves raw data for every claim.

The project is built around one rule: **every optimisation has a switchable
baseline, a correctness test, and a reproducible measurement.** No number in this
README is written unless it is in `results/` as raw data.

---

## 1. What is implemented

| Area | What exists | Baseline it is compared against |
|---|---|---|
| Model | Llama/Qwen2-style decoder-only Transformer (RMSNorm, RoPE, SwiGLU, GQA) | PyTorch `eager` attention |
| KV cache | contiguous (per-request region) and paged (blocks + block table + slot mapping) | no cache (full recompute) |
| Scheduling | serial, static batching, continuous batching (FCFS), all one scheduler | serial |
| Attention | `eager`, `sdpa`, `triton` (decode, online softmax) | `eager` |
| Real model | Qwen2-0.5B adapter, bit-exact logits vs Hugging Face | HF `Qwen2ForCausalLM` |
| Kernels | Triton: decode attention + vector add + row softmax + tiled matmul | PyTorch equivalents |
| Benchmarks | KV cache, paged KV, scheduler, attention, serving | see table above |

Everything runs on Mac CPU (and MPS) for development; formal GPU numbers come from a
CUDA host via one bootstrap script.

## 2. Quickstart (Mac, no GPU, no downloads)

```bash
# Python 3.12 + deps inside ./.venv (uv is the only external requirement)
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

.venv/bin/python -m pytest -m "not gpu" -q      # full CPU suite
.venv/bin/python examples/generate_tiny.py      # tiny model, greedy generation
```

Real model (≈1 GB download, needs network):

```bash
.venv/bin/python scripts/download_model.py --repo Qwen/Qwen2-0.5B
.venv/bin/python examples/generate_qwen2.py --model-path models/Qwen2-0.5B \
    --prompt "The capital of France is" --max-new-tokens 24
.venv/bin/python -m pytest tests/parity/test_hf_qwen2.py -q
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

<!-- RESULTS_TABLE -->

## 5. Reproduce

```bash
# CPU (Mac) — the numbers in section 4 labelled "CPU"
.venv/bin/python benchmarks/bench_kv_cache.py --device cpu --repeat 3 \
    --prompt-lens 128,512,1024,2048 --output-lens 32,128
.venv/bin/python benchmarks/bench_paged_kv.py --device cpu
.venv/bin/python benchmarks/bench_attention.py --device cpu --repeat 5
.venv/bin/python benchmarks/bench_scheduler.py --device cpu --concurrency 1,4
.venv/bin/python benchmarks/bench_serving.py --device cpu --num-requests 4 --prompt-len 128 --output-len 32

# or via config files
.venv/bin/python scripts/run_benchmark.py --config configs/benchmarks/kv_cache_cpu.yaml
```

Each run writes `results/<date>/<experiment>/{config.yaml,environment.json,raw.csv,summary.csv,notes.md}`.

## 6. Cloud GPU runbook

```bash
# on a fresh Linux + NVIDIA instance (AutoDL or any CUDA host)
git clone <this repo> && cd mini-llm-infra
bash scripts/bootstrap_autodl.sh --with-model   # uv + deps + fingerprint + CPU & GPU tests
REPEAT=30 bash scripts/run_gpu_benchmarks.sh    # all five experiments
```

`bootstrap_autodl.sh` is idempotent and refuses to run without `nvidia-smi`, so it
cannot silently produce fake CUDA numbers on a CPU box. See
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
* Paged reads gather before attention → an extra copy (measured).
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
