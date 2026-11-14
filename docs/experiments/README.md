# Experiments

Each file here is a *report* about one dataset under `results/`. The rule is simple:
every table cell is copied from a `summary.csv`, and the corresponding raw rows are
committed next to it. If a number is not in `results/`, it is not in a report.

| Report | Experiment | Data directory | Status |
|---|---|---|---|
| [kv-cache.md](kv-cache.md) | does a KV cache pay off, and how much memory does it cost | `results/2026-11-11/kv_cache/` | Mac CPU + MPS measured; CUDA pending |
| [paged-kv.md](paged-kv.md) | contiguous reservation vs fixed-size paging | `results/2026-11-11/paged_kv/` | Mac CPU simulation |
| [scheduling.md](scheduling.md) | serial vs static vs continuous batching, simultaneous and staggered arrivals | `results/2026-11-11/scheduler/`, `results/2026-11-14/scheduler_{poisson,interval,poisson_light}/` | Mac CPU |
| [attention-backends.md](attention-backends.md) | eager vs SDPA (vs Triton on CUDA) | `results/2026-11-11/attention/`, `attention_mps/` | Mac CPU + MPS; Triton pending |
| [serving.md](serving.md) | tiny model vs Hugging Face, identical weights | `results/2026-11-11/serving/` | Mac CPU; CUDA pending |
| [serving-qwen2.md](serving-qwen2.md) | **Qwen2-0.5B** vs Hugging Face, identical weights | `results/2026-11-14/serving_qwen2_cpu/` | Mac CPU; CUDA pending |
| [hf-parity.md](hf-parity.md) | Qwen2-0.5B vs Hugging Face logits/tokens | `pytest tests/parity/test_hf_qwen2.py` | Mac CPU, bit-exact |

## Regenerating

Every report lists its own command. In general:

```bash
# one experiment
uv run python benchmarks/bench_kv_cache.py --device cpu --repeat 3 \
    --prompt-lens 128,512,1024,2048 --output-lens 32,128

# tables from the stored data (no re-running, no hand editing)
uv run python scripts/summarize_results.py --results-dir results/<date>/<experiment> \
    --columns cache_backend,prompt_len,output_len,phase,latency_ms_p50

# plots
uv run python scripts/plot_results.py --results-dir results/<date>/<experiment> \
    --metric latency_ms --x prompt_len --group cache_backend
```

## Reading the status column

* **Mac CPU / MPS** — measured on the development laptop (Apple M5). Relative
  comparisons only; never mixed with CUDA numbers.
* **CUDA pending** — the code path exists and is covered by GPU tests, but no formal
  GPU run has been executed yet. Those numbers must come from
  `bash scripts/run_gpu_benchmarks.sh` on a CUDA host, in a new results directory.
