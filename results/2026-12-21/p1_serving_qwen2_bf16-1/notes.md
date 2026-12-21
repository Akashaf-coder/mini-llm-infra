# Serving comparison: mini-llm-infra vs Hugging Face

## Question
With identical weights, dtype and device, how does continuous batching with a paged
KV cache compare with an HF static batch using the HF KV cache?

## Method
Model `Qwen2-0.5B` (24 layers, 896
hidden, GQA 14/2),
dtype bfloat16, device `cuda`. Greedy decoding. Workloads:
[('fixed', 4), ('mixed', 4)]. HF uses a left-padded static batch and
`use_cache=True`.

## Limitations
- HF's TTFT is the prefill of the whole batch; per-request TTFT is not exposed by
  that API, so it is labelled as batch prefill rather than request TTFT.
- HF batching pads to the longest prompt; our engine pads per prefill batch too, so
  both waste work, but not necessarily equally (`padding_waste_tokens` in summary).
- No torch.compile, no quantization, no CUDA graphs on either side.
- With `--serving-repeat > 1`, per-repeat rows are retained and summary rows add
  P50/P95/P99 over the repeats; a single repeat is still the default for comparability
  with the earlier dataset.
- CPU/MPS numbers are dominated by host overhead for small models.

## Conclusion
Read summary.csv: compare `tokens_per_sec` and `ttft_ms` per workload. A smaller
engine is not automatically faster; what is claimed is the *mechanism*, measured.
