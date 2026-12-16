# Experiment: serving Qwen2-0.5B — this engine vs Hugging Face (CPU)

**Date**: 2026-11-14
**Data**: `results/2026-11-14/serving_qwen2_cpu/`
**Commands**:
```bash
uv run python scripts/download_model.py --repo Qwen/Qwen2-0.5B
uv run python benchmarks/bench_serving.py --device cpu --num-requests 4 \
    --prompt-len 128 --output-len 16 --max-num-seqs 4 \
    --hf-path models/Qwen2-0.5B --experiment-name serving_qwen2_cpu
```
**Environment**: Apple M5, macOS 27.0.1, PyTorch 2.15.0, transformers 5.22.2, **CPU**,
float32, source commit `f2768a7` (`git_dirty = false`).

## Question

Does the mechanism still pay off on a *real* 494 M-parameter checkpoint, or was the
tiny-model result (see `serving.md`) an artefact of host overhead?

## Setup

* Weights: `Qwen/Qwen2-0.5B`, 24 layers, hidden 896, GQA 14/2, tied embeddings,
  `max_position_embeddings = 131072`, `rope_theta = 1e6`.
* **ours**: `InferenceEngine`, continuous batching, paged KV (block 16), greedy.
* **hf**: the same checkpoint loaded directly with `AutoModelForCausalLM.from_pretrained`,
  greedy loop with `use_cache=True` and a left-padded static batch.
* Both run fp32 on CPU with identical prompts and `max_new_tokens = 16`.
* Workloads (4 requests each): `fixed` (all prompts 128 tokens) and `mixed`
  (two prompts 32–64 tokens, two prompts 256–512 tokens), all arriving at t = 0.

## Results

| workload | implementation | wall ms | tok/s | TTFT |
|---|---|---|---|---|
| fixed | mini-llm-infra | **3 092.5** | **20.7** | **620.9 ms** |
| fixed | hf-transformers | 3 228.6 | 19.8 | 1 016.8 ms |
| mixed | mini-llm-infra | **4 402.7** | **14.5** | **1 444.6 ms** |
| mixed | hf-transformers | 6 347.1 | 10.1 | 3 770.7 ms |

Derived, same GPU→CPU run:

| workload | throughput | TTFT |
|---|---|---|
| fixed | 1.04× faster | **1.64× lower** |
| mixed | **1.44× faster** | **2.61× lower** |

## GPU results

> **Errata 2026-12-17:** the GPU serving rows in this file were labelled SDPA but actually
> ran eager attention: `bench_serving` built the model before setting the backend, and
> `InferenceEngine.from_config` does not rebuild a passed model. HF was built with eager
> attention too. The numbers are retained as eager-vs-eager measurements, not SDPA/fused
> comparisons; rerun with `--attention-backend sdpa` after commit `d996b3d`. See
> [errata](errata-2026-12-17-serving-backend.md).
 (RTX 4090, fp16)

**Data**: `results/2026-11-19/serving_qwen2_cuda/` — 8 requests × 256-token prompts,
64 output tokens, `max_num_seqs = 8`, token budget 3584 (whole batch prefills in one
step), SDPA on the engine side, both sides warmed at the workload's shape.

| workload | implementation | wall ms | tok/s | TTFT |
|---|---|---|---|---|
| fixed | mini-llm-infra | 2 031 | 252 | 55 ms |
| fixed | hf-transformers | **1 062** | **482** | **20 ms** |
| mixed | mini-llm-infra | 2 250 | 228 | 61 ms |
| mixed | hf-transformers | **1 096** | **467** | **20 ms** |

HF is **1.91× (fixed) and 2.05× (mixed) faster** on the GPU, with TTFT 2.8–3.1× better.
This is the reverse of the CPU result (engine 1.04×/1.44× faster), and both are real.

### The arithmetic that explains it

* Engine: **31.7–35.2 ms per scheduling step** for a 24-layer model at batch 8, i.e.
  ~1.3–1.5 ms per layer per step.
* HF: 1 062 ms for 512 generated tokens at batch 8 ≈ **2.1 ms per step**.

Per layer per step, the engine spends its time in: a paged gather that materialises
`[batch, heads, tokens, head_dim]` for each of 24 layers, `index_copy_` writes into the
paged pool, and ~10 unfused PyTorch ops per layer launched one by one. HF reads a
contiguous cache with fused attention and a fraction of the launches. On a 4090 the
0.5B model's arithmetic is a few hundred microseconds, so overhead *is* the runtime.

That is the honest state of this project on GPU: correct, instrumented, reproducible —
and about 2× slower than the reference implementation for this model size. The CPU
numbers and the mechanism measurements are the parts that stand; the GPU throughput is
behind, and the roadmap names the three fixes (fused paged-attention kernel, CUDA graphs,
fewer host-device synchronisations).

## Interpretation

1. **On the real checkpoint the engine wins both workloads**, unlike the 0.8 M-parameter
   model where HF won the uniform case by 1.6×. With 24 layers, a step costs ~200 ms,
   so the engine's Python-level bookkeeping (scheduler, input builder, metadata, paged
   gather) is a small share instead of the dominant one. That is the most useful result
   in this project: the tiny-model numbers were *pessimistic for the engine*, and the
   real model shows the mechanism clearly.
2. **TTFT is where batching shows up, and it shows up most on mixed lengths**: 1.64×
   better on uniform prompts (620.9 vs 1016.8 ms — the engine's prefill never pads all
   four requests to a common width) and **2.61×** better on mixed lengths
   (1 444.6 vs 3 770.7 ms), because HF pads every request to the 512-token prompt and
   cannot return the 32-token ones early, while the scheduler admits and finishes the
   short requests first.
3. **Throughput follows once padding is real work**: mixed lengths give HF's static
   batch 512-token padding to pay on every step, so the engine is 1.44× faster in total
   tokens/s. On uniform prompts the difference is small (4%), as expected — there is
   nothing to schedule.
4. **Absolute numbers are CPU-bound**: 15–21 output tokens/s for a 0.5B model in fp32
   on a laptop is consistent with memory bandwidth limits, not with engine quality.
   These are latency-distribution comparisons, not a throughput claim about GPUs.

## Limitations

* CPU fp32 and GPU fp16 are both measured; GPU bfloat16 is not.
* The GPU run is a single 8-request workload per case, one repeat — enough to establish
  the ~2× gap, not enough for percentiles.
* 4 requests × 16 output tokens, one repeat: enough to separate TTFT (where the effect
  is large) and throughput (where it is 4–44%), not enough for P99 or run-to-run
  variance.
* All requests arrive at t = 0; staggered arrivals would favour continuous batching
  further (static cannot backfill) and were not measured.
* HF's TTFT is the prefill of the whole padded batch; ours is per request. The
  comparison therefore credits HF with a single batched prefill — it makes the result
  conservative, not flattering.
* No `torch.compile`, CUDA graphs, quantization or flash-attention on either side.
* One model family (Qwen2); no second architecture was adapted.

## Conclusion

On the real Qwen2-0.5B checkpoint, continuous batching with a paged KV cache is 1.04×
faster on uniform prompts and 1.44× faster on mixed lengths, with TTFT 1.64× and 2.61×
lower respectively. The tiny-model experiment understated the engine's advantage
because per-step host overhead dominated there; both datasets are kept and reported.
