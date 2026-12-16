# Experiment: serving — this engine vs Hugging Face (identical weights)

**Date**: 2026-11-11
**Data**: `results/2026-11-11/serving/`
**Command**:
```bash
uv run python benchmarks/bench_serving.py --device cpu --num-requests 4 \
    --prompt-len 128 --output-len 32
```
**Environment**: Apple M5, macOS 27.0.1, PyTorch 2.15.0, transformers 5.22.2, CPU,
float32, tiny model (821 K params), no concurrent load.

## Question

With identical weights, dtype and device, how does continuous batching with a paged
KV cache compare with a Hugging Face static batch using HF's own KV cache?

## Setup

* **ours**: `InferenceEngine`, continuous batching, paged KV (block 16), greedy.
* **hf**: `Qwen2ForCausalLM` loaded from `adapter.to_hf_state_dict(model)` — literally
  the same tensors — greedy loop with `use_cache=True` and a left-padded static batch.
* Workloads (4 requests, 32 output tokens each): `fixed` (all prompts 128 tokens) and
  `mixed` (two prompts 32–64 tokens, two prompts 256–512 tokens), all arriving at t = 0.

## Results

| workload | implementation | wall ms | tok/s | TTFT |
|---|---|---|---|---|
| fixed | mini-llm-infra | 60.8 | 2 105 | 9.1 ms |
| fixed | hf-transformers | **38.4** | **3 330** | 8.4 ms |
| mixed | mini-llm-infra | 85.0 | 1 506 | **17.8 ms** |
| mixed | hf-transformers | 83.3 | **1 537** | 34.6 ms |

## GPU results

> **Errata 2026-12-17:** the GPU serving rows in this file were labelled SDPA but actually
> ran eager attention: `bench_serving` built the model before setting the backend, and
> `InferenceEngine.from_config` does not rebuild a passed model. HF was built with eager
> attention too. The numbers are retained as eager-vs-eager measurements, not SDPA/fused
> comparisons; rerun with `--attention-backend sdpa` after commit `d996b3d`. See
> [errata](errata-2026-12-17-serving-backend.md).
 (RTX 4090, fp16, fair token budget)

**Data**: `results/2026-11-19/serving/` — 8 requests, 512-token prompts, 128 output
tokens, `max_num_seqs = 8`, token budget 4096 (the whole batch can prefill in one step,
as HF does), attention backend SDPA for the engine to match HF's fused kernel, and both
implementations warmed at the workload's shape before measuring.

| workload | implementation | wall ms | tok/s | TTFT |
|---|---|---|---|---|
| fixed | mini-llm-infra | 730 | 1 402 | 9 ms |
| fixed | hf-transformers | **588** | **1 741** | **6 ms** |
| mixed | mini-llm-infra | 850 | 1 205 | 7 ms |
| mixed | hf-transformers | **444** | **2 304** | **4 ms** |

The engine is **1.24× (fixed) and 1.91× (mixed) slower** than HF here — the opposite of
the CPU result in the section above, and the opposite of the first, mis-configured GPU
run (5.2× slower) that this run replaces.

### Why the GPU ranking flips

Our step costs **5.7–6.6 ms** on this workload (730 ms / 128 steps). HF's whole batched
generation costs 588 ms for the same 8×128 tokens, i.e. ~4.6 ms per step for eight
sequences. The difference is per-step overhead: the engine issues a Python-level loop of
unfused ops per layer plus a paged gather per layer, while HF runs fused kernels over a
contiguous cache. At 4090 speeds the arithmetic of an 821 K-parameter model is noise, so
the overhead is the entire measurement.

On mixed prompts HF pads every request to the longest prompt (256–512) while the engine
does not, which closes part of the throughput gap but not the step-overhead gap.

## Interpretation

1. **Uniform + simultaneous: Hugging Face wins by 1.6×** (3 330 vs 2 105 tok/s) and is
   slightly quicker to first token. With identical shapes there is nothing to schedule,
   and our per-step overhead — scheduler, input builder, metadata construction, paged
   gather — is pure cost on a 0.8 M-parameter model whose whole step takes ~2 ms. This
   is reported as measured; no batching claim survives this workload.
2. **Mixed lengths: TTFT halves, throughput is a wash.** TTFT P50 is 17.8 ms versus
   34.6 ms (1.9× better), because HF pads every request to the longest prompt (256–512
   tokens) and cannot return the short requests early, while the scheduler admits them
   in the same step. Aggregate throughput is essentially tied (1 506 vs 1 537 tok/s,
   −2%), so the honest claim is about *latency distribution*, not total tokens.
3. **The TTFT comparison favours HF, not us.** HF's TTFT here is the prefill of the
   whole padded batch (its API does not expose per-request first-token time); our TTFT
   is per request. Even with that advantage, HF's mixed-workload TTFT is 1.9× worse.
4. **Why throughput does not improve**: the mixed workload has only 4 requests, so the
   engine runs a handful of steps; static batching's padding waste (≈3.5 k tokens,
   measured in the scheduler experiment) is small in absolute terms, and the per-step
   Python overhead of a general engine outweighs it. The mechanism shows up in latency,
   which is what the scheduler experiment measures at larger scale.

## Limitations

* Tiny random-weight model: per-step host overhead dominates and penalises the more
  general engine. The Qwen2-0.5B path exists and is measured separately
  (`serving-qwen2.md`) on both CPU and GPU.
* All requests arrive at t = 0; staggered arrivals would widen the gap in our favour
  and were not measured here.
* HF's static batch uses left padding, ours right padding — both waste work, differently.
* No `torch.compile`, CUDA graphs or quantization on either side.
* One repeat per configuration; no variance estimate.

## Conclusion

On the easiest workload (uniform, simultaneous) Hugging Face is 1.6× faster and this
engine makes no claim there. On the workload the engine is designed for (mixed
lengths) it halves TTFT (17.8 vs 34.6 ms) while total throughput is unchanged — a
latency-distribution win, not a throughput win, and reported as such.
