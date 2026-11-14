# Cloud GPU runbook (AutoDL / any Linux + NVIDIA host)

The spec requires that formal performance data comes from a CUDA host with a recorded
environment fingerprint, and that Mac numbers are never mixed into it. This runbook
is the exact sequence to follow.

## 0. Before you rent

* Know which GPU you need. For this project a single **RTX 4090 / A10 / A100 40GB** is
  plenty: the model is 0.5B and the experiments are single-GPU by design.
* Budget disk: ~5 GB (venv + torch) + 1 GB (Qwen2-0.5B) + results.
* Do **not** rent by the hour without syncing results before shutdown.

## 1. Create the instance

1. Pick an image with a CUDA 12.x driver and Python ≥ 3.10 (AutoDL images ship a
   working `torch`; we reinstall into a private venv anyway).
2. Prefer a persistent data disk; put `models/` and `results/` there if the instance
   is ephemeral.
3. Note the GPU model in your experiment log — it goes into `environment.json`.

## 2. Get the code and bootstrap

```bash
git clone <repo> mini-llm-infra && cd mini-llm-infra
bash scripts/bootstrap_autodl.sh            # uv, python 3.12, deps, fingerprint, tests
bash scripts/bootstrap_autodl.sh --with-model   # + Qwen2-0.5B (1 GB)
```

The script:

1. refuses to continue without `nvidia-smi`;
2. installs `uv` into `./.toolchain` and Python 3.12 into the same tree (no system
   Python is touched);
3. creates `.venv` and installs `-e ".[dev,cuda]"` (Triton only on Linux);
4. writes `results/env.json` **before** any measurement;
5. runs `pytest -m "not gpu"` then `pytest -m gpu`.

If step 5 fails, stop. A GPU host with failing GPU tests must not produce benchmark
data.

The bootstrap also runs `scripts/preflight_gpu.py --require-cuda` right after the
fingerprint: it checks that the GPU is visible, the benchmarks dispatch, the GPU tests
collect, the shell scripts parse and there is enough disk — so a broken image fails in
seconds instead of after a 20-minute benchmark run. Run it manually at any time:

```bash
uv run python scripts/preflight_gpu.py --require-cuda
```

## 3. Formal benchmark run

```bash
REPEAT=30 bash scripts/run_gpu_benchmarks.sh
```

This runs, in order: KV cache → paged KV → attention (eager/sdpa/triton) → scheduler
→ serving, writing `results/<date>/<experiment>/` for each and a log per experiment
under `results/<date>/logs/`.

Rules enforced by the script and by convention:

* nothing else runs on the GPU during the run (no downloads, no training);
* warmup ≥ 10, repeats ≥ 30 unless a configuration is too slow — then the exception
  must be written into that experiment's `notes.md`;
* CUDA timing uses `torch.cuda.Event` (`utils/timing.py`), never unsynchronised wall
  clock.

## 4. Plots and retrieval

```bash
uv run python scripts/plot_results.py --results-dir results/<date>/kv_cache \
    --metric latency_ms --x prompt_len --group cache_backend
rsync -av results/ you@laptop:~/mini-llm-infra/results/
```

Sync `results/` (raw.csv included) before shutting down. `models/` and `.cache/` are
disposable.

## 5. What to check before trusting a number

| Check | Where |
|---|---|
| GPU name / driver / CUDA / torch / Triton recorded | `environment.json` |
| git commit recorded and `git_dirty=false` | `environment.json` |
| warmup and repeat counts non-zero | `config.yaml` |
| failures present as rows, not missing | `raw.csv` (`status=error`) |
| TTFT and TPOT reported separately | `summary.csv` |
| same GPU across compared configs | compare `environment.json` of both runs |

## 6. Cross-device discipline

* Mac CPU/MPS results stay in their own directories and their own tables.
* Changing GPU type, driver or torch version ⇒ new results directory, no exceptions.
* Never compute a speedup ratio between two different GPUs, and never between a Mac
  and a GPU.
