# Results

One directory per experiment run: `results/<date>/<experiment>/`, each containing

| file | content |
|---|---|
| `config.yaml` | the exact knobs used for the run |
| `environment.json` | OS, CPU/GPU, driver, torch/CUDA/Triton, git commit, dirty flag |
| `raw.csv` | one row per repeat (and per request, for scheduler/serving) |
| `summary.csv` | aggregated per configuration (n, p50, mean, p95, p99) |
| `notes.md` | question, method, limitations, conclusion for that run |
| `plot.png` | optional, produced by `scripts/plot_results.py` |

`raw.csv` is the source of truth. The reports in `docs/experiments/` quote
`summary.csv`; `scripts/summarize_results.py --from-raw` can recompute the aggregates
from raw data at any time.

## Datasets in this repository

| dataset | host | device | notes |
|---|---|---|---|
| `2026-11-11/kv_cache` | Apple M5 | CPU | fp32, batch 1, 3 repeats |
| `2026-11-11/kv_cache_mps` | Apple M5 | MPS | same code path, separate numbers — never mixed with CPU/CUDA |
| `2026-11-11/paged_kv` | Apple M5 | CPU | memory simulation, no model execution |
| `2026-11-11/attention` | Apple M5 | CPU | kernel-only matrix |
| `2026-11-11/attention_mps` | Apple M5 | MPS | kernel-only matrix |
| `2026-11-11/scheduler` | Apple M5 | CPU | serial/static/continuous × concurrency |
| `2026-11-11/serving` | Apple M5 | CPU | ours vs Hugging Face, identical weights |

## Missing dataset: CUDA

No NVIDIA GPU was available when this dataset was produced, so there are **no CUDA
results** in this directory. Producing them is one command on a GPU host:

```bash
bash scripts/bootstrap_autodl.sh --with-model
REPEAT=30 bash scripts/run_gpu_benchmarks.sh
```

The resulting directory will be `results/<date>/...` with `environment.json` showing
the GPU name, driver, CUDA and Triton versions. Mac and CUDA numbers must not be
combined into a single ratio.
