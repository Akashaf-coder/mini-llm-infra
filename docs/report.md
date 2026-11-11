# mini-llm-infra — technical report

**Project**: a single-node LLM inference engine with a controlled benchmark suite.
**Period covered**: 8-week plan, executed as one continuous build.
**Repo commit at time of runs**: `0ff3f8b` (see each `environment.json`).
**Hosts**: Apple M5 / 24 GB / macOS 27.0.1 / PyTorch 2.15.0 / transformers 5.22.2.
CUDA data: **not collected yet** — the GPU suite is written and ready
(`scripts/bootstrap_autodl.sh`, `scripts/run_gpu_benchmarks.sh`).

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
Tests: **207 CPU/MPS + 16 CUDA-marked**, `pytest -m "not gpu"` green.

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
| 128 / 32 | 212 ms | 81 ms | 2.6× | 143.5 → 4.97 |
| 512 / 128 | 4 386 ms | 368 ms | 11.9× | 575.5 → 4.99 |
| 2048 / 128 | 32 912 ms | 521 ms | **63.1×** | 2 112 → 17.0 |

TPOT is the mechanism-level metric: 257.2 ms → 2.6 ms per token at 2048 context,
and it stays flat for the cached path as context grows. The gap between the work
reduction (≈32× fewer forward tokens) and the wall-clock speedup (2.6–63×) is the
fixed per-step overhead that the cache cannot remove — which is what batching attacks
next.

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
| serial | 1 | 822 | 162 ms | 300 ms | 0.44 |
| static | 4 | 1 758 | 45 ms | 146 ms | 0.36 |
| continuous | 4 | **1 866** | **43 ms** | **137 ms** | **0.34** |

Under long prompts (2048 → 32) the bottleneck moves to prefill and concurrency buys
only 137 → 176 tok/s. Static batching's fairness CV can be 0.00 while its tail is the
worst — finishing everyone at once is not fairness.

### 3.4 Attention backends: SDPA wins almost everywhere, but not everywhere

Kernel-only, CPU (`docs/experiments/attention-backends.md`):

| shape | phase | eager | SDPA | speedup |
|---|---|---|---|---|
| mha 4×64 | prefill 1024 | 5.88 ms | **2.20 ms** | 2.7× |
| gqa 8/2×64 | prefill 1024 | 13.83 ms | **5.32 ms** | 2.6× |
| gqa 8/1×128 | prefill **128** | **0.65 ms** | 0.74 ms | **0.9× (slower)** |
| gqa 8/1×128 | decode 1024 | 0.11 ms | **0.08 ms** | 1.4× |

On MPS the SDPA advantage is 5.8–8.6× because launch overhead per eager op dominates.
Prefill is compute-bound, decode is bandwidth-bound: one claim cannot cover both.

### 3.5 Serving: honest result, both directions

Identical weights, CPU, 4 requests × 32 tokens (`docs/experiments/serving.md`):

| workload | ours | Hugging Face |
|---|---|---|
| uniform (all 128 tokens, simultaneous) | 2 219 tok/s | **3 367 tok/s** |
| mixed (32–64 and 256–512 tokens) | **1 614 tok/s**, TTFT **17.5 ms** | 1 451 tok/s, TTFT 36.6 ms |

Hugging Face is faster on the easiest workload; continuous batching is 11% faster and
2.1× better on TTFT when lengths differ. Both are reported.

### 3.6 MPS is not a free speedup

On the same tiny model, MPS decode costs 12–18 ms/token versus 2–5 ms on CPU, and at
128/32 the cached MPS path (408.8 ms) is *slower* than the uncached CPU-like path
(392.5 ms): per-op launch overhead dominates a 0.8 M-parameter model. Mac MPS data is
kept in its own directory and never merged with CUDA.

## 4. Bottleneck summary (what the numbers say)

| Workload regime | Bottleneck | Evidence |
|---|---|---|
| short prompt, short output, batch 1 | per-step host overhead | 32× less work → only 2.6× less time |
| long prompt | prefill compute | 2048-token prefill = 201 ms on CPU |
| decode, long context, cached | KV read bandwidth (and gather when paged) | TPOT flat, paged 5–15% slower |
| many concurrent short requests | batching / admission policy | 2.3× throughput at conc 4 |
| long prompts + many requests | prefill scheduling (chunking absent) | throughput 137→176 tok/s only |

## 5. Limitations (all measured or explicitly unmeasured)

1. **No CUDA data yet.** The Triton kernel, fp16/BF16 paths and the GPU benchmarks are
   written and tested-by-marker but have not been executed on a GPU.
2. Right-padded prefill wastes work on mixed lengths (`padding_waste_tokens`).
3. Paged attention gathers before the kernel; a varlen paged kernel would remove it.
4. No preemption: a KV-starved request stalls, then errors (`max_stalled_steps`).
5. Tiny random-weight model dominates CPU/MPS numbers with host overhead; only
   relative comparisons are claimed.
6. Single repeat per scheduling/serving configuration (per-request rows do give a
   distribution, but run-to-run variance is not characterised).
7. No vLLM/SGLang comparison; Hugging Face is the only external baseline.
8. Triton kernel covers decode only; prefill falls back to eager and is counted.

## 6. Reproduction

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
uv run pytest -m "not gpu" -q                 # 207 passed
uv run python scripts/download_model.py       # Qwen2-0.5B, 1 GB
uv run pytest tests/parity/test_hf_qwen2.py   # bit-exact vs HF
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
* "Measured a 2.6×–63× end-to-end KV-cache speedup on a CPU laptop, and explained why
  the speedup is smaller than the work reduction; identified the remaining bottleneck
  as per-step overhead."
* "Doubled admissible KV concurrency (8 → 16) and reduced reservation waste from
  60–72% to 0.7–8% with block paging on the same memory pool."

Not defensible, and therefore never written: any GPU speedup ratio, any comparison
against vLLM, any "production-ready" claim.
