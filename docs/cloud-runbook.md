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
   is ephemeral (AutoDL: `/root/autodl-tmp`, wiped-free across restarts, unlike the
   system disk).
3. Note the GPU model in your experiment log — it goes into `environment.json`.

## 1b. Mainland China (AutoDL) specifics

Three things behave differently behind the GFW, and all three are handled by one flag:

```bash
bash scripts/bootstrap_autodl.sh --mirror cn --with-model
```

| Problem | What `--mirror cn` does |
|---|---|
| `huggingface.co` times out | sets `HF_ENDPOINT=https://hf-mirror.com` (also honoured by `scripts/download_model.py`) |
| `uv python install` pulls from GitHub | sets `UV_PYTHON_INSTALL_MIRROR` to the NJU mirror of python-build-standalone |
| PyPI is slow (`torch` is ~2.5 GB) | sets `UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple` |

Existing environment variables always win, so a host with its own mirror keeps it.
`--dry-run` prints the whole plan without changing anything (works on a laptop).

**No-GPU ("无卡") mode.** Renting a GPU by the hour while downloading torch is
wasteful. In the platform's CPU-only mode, install and download first, then switch the
instance to a GPU:

```bash
bash scripts/bootstrap_autodl.sh --setup-only --mirror cn --with-model
# ... switch to a GPU instance / enable the GPU ...
bash scripts/bootstrap_autodl.sh --skip-tests --with-model   # fingerprint + preflight
REPEAT=30 bash scripts/run_gpu_benchmarks.sh
```

**Uploading the code.** These rental hosts usually have no repository remote. From the
laptop:

```bash
git archive --format=tar.gz --prefix=mini-llm-infra/ -o /tmp/mini-llm-infra.tar.gz HEAD
# then upload that 0.5 MB file (JupyterLab "Upload", or scp) to /root/autodl-tmp
tar xzf mini-llm-infra.tar.gz -C /root/autodl-tmp
```

Keep the working copy on the persistent data disk (`/root/autodl-tmp`, `/workspace`,
`~/autodl-tmp`) — the system disk is wiped with the instance on AutoDL.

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

## 2b. When the model download crawls

The benchmark suite runs on the tiny random-weight model in `configs/tiny.yaml` and
**does not need Qwen2-0.5B at all**. Only `tests/parity/test_hf_qwen2.py` and the
real-model serving experiment do. So the fastest path on a slow link is:

1. `Ctrl-C` the download (partial files are kept — the transfer resumes);
2. run the benchmarks on a quiet network;
3. fetch the model afterwards, or skip it and note in the report that GPU parity was
   verified indirectly (CPU parity is bit-exact; see `docs/experiments/hf-parity.md`).

Options in order of speed from mainland China:

```bash
# a) AutoDL academic acceleration, then the mirror
source /etc/network_turbo
export HF_ENDPOINT=https://hf-mirror.com

# b) ModelScope (Qwen publishes the same checkpoint there)
uv pip install modelscope
uv run python scripts/download_model.py --backend modelscope

# c) parallel HF transfers
uv pip install hf_transfer
export HF_HUB_ENABLE_HF_TRANSFER=1
uv run python scripts/download_model.py --workers 8
```

`scripts/download_model.py --backend auto` tries huggingface_hub first, then falls back
to ModelScope, and prints the three remedies above when both fail.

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
tar czf results.tar.gz results/          # small: the whole dataset is ~1 MB
# from the laptop:
scp -r root@<host>:/root/autodl-tmp/mini-llm-infra/results/ ./results/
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
