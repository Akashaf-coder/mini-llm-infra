# Results

One directory per experiment run: `results/<date>/<experiment>/`, each containing

| file | content |
|---|---|
| `config.yaml` | the exact knobs used for the run |
| `environment.json` | OS, CPU/GPU, driver, torch/CUDA/Triton, git commit, dirty flag |
| `raw.csv` | one row per repeat (and per request, for scheduler/serving) |
| `summary.csv` | aggregated per configuration (n, p50, mean, p95, p99) |
| `notes.md` | question, method, limitations, conclusion for that run |
| `plot.png` | optional figure, produced by `scripts/plot_results.py` (e.g. `--metric latency_ms --x prompt_len --group cache_backend --where phase=e2e --where output_len=32`) |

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
| `2026-11-11/serving` | Apple M5 | CPU | ours vs Hugging Face, identical weights (tiny model) |
| `2026-11-14/serving_qwen2_cpu` | Apple M5 | CPU | ours vs Hugging Face, real Qwen2-0.5B weights, fp32 |
| `2026-11-14/scheduler_poisson` | Apple M5 | CPU | serial/static/continuous under Poisson arrivals, mean 10 ms (overloaded) |
| `2026-11-14/scheduler_interval` | Apple M5 | CPU | same, fixed-interval arrivals, 10 ms |
| `2026-11-14/scheduler_poisson_light` | Apple M5 | CPU | same, Poisson mean 80 ms (underloaded) — load-sensitivity control |

Plots present in this dataset: `kv_cache/` (latency vs prompt length, output 32),
`attention/` (kernel latency per shape, prefill), `scheduler/` (throughput vs
concurrency, short-in-short-out). Figures are illustrative; the CSVs are authoritative.

## Measurement conditions

The 2026-11-11 dataset was produced with **no other CPU-heavy process running** on the
machine (no tests, no lint, no downloads). An earlier pass taken while the test suite
and `mypy` were running in parallel produced latencies 2–3× worse and was discarded —
it is not in this directory and is not quoted anywhere in `docs/`.

`git_dirty` in each `environment.json` reports whether *tracked* files differed from
the recorded commit at run time (untracked result directories are ignored). All four
`2026-11-14` datasets report `dirty=false`.

The `2026-11-11` datasets report `dirty=true`, and the reason is specific: before that
re-run the previous (contaminated) result files were deleted from the working tree, and
deleting *tracked* files counts as a modification. The source code itself matched the
recorded commit `f4d5e75`; the rerun was made precisely to replace those files. This is
verifiable with `git log --stat` and `git show f4d5e75 -- results/`.

## Commit hashes in this dataset

`environment.json` records the commit that produced each run. That history is preserved
as committed — it is deliberately *not* rewritten to change authorship — so every hash
still resolves locally and on the remote. See
[`docs/decisions/0007-authorship-and-history.md`](../docs/decisions/0007-authorship-and-history.md).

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
