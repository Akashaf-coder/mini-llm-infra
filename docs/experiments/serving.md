# Experiment: serving — this engine vs Hugging Face (identical weights)

**Date**: 2026-11-11
**Data**: `results/2026-11-11/serving/`
**Command**:
```bash
uv run python benchmarks/bench_serving.py --device cpu --num-requests 4 \
    --prompt-len 128 --output-len 32
```
**Environment**: Apple M5, macOS 27.0.1, PyTorch 2.15.0, transformers 5.22.2, CPU,
float32, tiny model (821 K params).

## Question

With identical weights, dtype and device, how does continuous batching plus a paged
KV cache compare with a Hugging Face static batch using HF's own KV cache?

## Setup

* **ours**: `InferenceEngine`, continuous batching, paged KV (block size 16),
  greedy decoding.
* **hf**: `Qwen2ForCausalLM` weights loaded from `adapter.to_hf_state_dict(model)` —
  i.e. literally the same tensors — greedy loop with `use_cache=True` and a
  left-padded static batch.
* Workloads (4 requests, 32 output tokens each):
  * `fixed`: all prompts 128 tokens, all arrive at t = 0;
  * `mixed`: two prompts 32–64 tokens, two prompts 256–512 tokens, all at t = 0.

## Results

| workload | implementation | wall ms | tok/s | TTFT |
|---|---|---|---|---|
| fixed | mini-llm-infra | 57.7 | 2 219 | 8.4 ms |
| fixed | hf-transformers | **38.0** | **3 367** | 7.2 ms |
| mixed | mini-llm-infra | **79.3** | **1 614** | **17.5 ms** |
| mixed | hf-transformers | 88.2 | 1 451 | 36.6 ms |

## Interpretation

1. **Uniform, simultaneous requests: HF wins (3 367 vs 2 219 tok/s).** This is the
   expected result and it is reported as measured. With every prompt identical and
   already arrived, static batching is optimal, and our per-step overhead
   (scheduler, input builder, metadata construction, paged gather) is pure cost on a
   0.8 M-parameter model where a step is ~2 ms. The honest conclusion is that this
   engine is not faster than HF on the easiest possible workload.
2. **Mixed lengths: continuous batching wins** — 1 614 vs 1 451 tok/s (+11%) and
   TTFT 17.5 ms vs 36.6 ms (2.1× better). The mechanism is visible: HF pads every
   request to the longest prompt (256–512 tokens) and cannot start short requests
   early, whereas the scheduler admits them in the same step and they finish first.
   TTFT is where head-of-line blocking shows up, and it is the metric that moves most.
3. **TTFT definition differs and is labelled**: for HF, TTFT is the prefill of the
   whole padded batch (its API does not expose per-request first-token time); for
   ours it is per request. The comparison is therefore *favourable to HF* — it is
   getting credit for one batched prefill — which strengthens the mixed-result
   conclusion rather than weakening it.
4. **Scale caveat**: on a GPU with a 0.5B model, per-step overhead is amortised much
   better and both systems would look different. This experiment measures the
   *mechanism* on a machine where we can run it reproducibly, not a
   production throughput claim.

## Limitations

* Tiny random-weight model: per-step host overhead dominates and penalises the more
  general engine. The Qwen2-0.5B path exists (`--hf-path models/Qwen2-0.5B`) but was
  not part of this formal run (CPU time budget).
* All requests arrive at t = 0. With staggered arrivals the static batch would also
  have to wait, widening the gap further — not measured here.
* No `torch.compile`, no CUDA graphs, no quantization on either side.
* HF's static batch uses left padding; ours uses right padding. Both waste work on
  mixed lengths, differently.
* One repeat per configuration; no variance estimate.

## Conclusion

On the easiest workload (uniform, simultaneous) Hugging Face is 1.5× faster; on the
workload the engine is designed for (mixed lengths) continuous batching is 11% faster
in throughput and 2.1× better in TTFT. Both directions are reported because both are
true, and the difference is explained by admission policy rather than by the model.
