#!/usr/bin/env bash
# Bootstrap a CUDA host (AutoDL or any Linux + NVIDIA box) for mini-llm-infra.
#
#   bash scripts/bootstrap_autodl.sh                 # install, fingerprint, test
#   bash scripts/bootstrap_autodl.sh --skip-tests    # install + fingerprint only
#   bash scripts/bootstrap_autodl.sh --with-model    # also download Qwen2-0.5B
#   bash scripts/bootstrap_autodl.sh --bench         # ... and run all GPU benchmarks
#
# Design notes:
#  * never touches a system Python; everything lives in ./.venv and ./.toolchain;
#  * the fingerprint is written before any measurement, because a result without
#    an environment is not a result;
#  * GPU tests run after CPU tests, so a broken base install fails fast and cheap.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

SKIP_TESTS=0
WITH_MODEL=0
RUN_BENCH=0
for arg in "$@"; do
  case "$arg" in
    --skip-tests) SKIP_TESTS=1 ;;
    --with-model) WITH_MODEL=1 ;;
    --bench) RUN_BENCH=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TOOLCHAIN="${REPO_ROOT}/.toolchain"
export UV_PYTHON_INSTALL_DIR="${TOOLCHAIN}/python"
export UV_CACHE_DIR="${TOOLCHAIN}/cache"
export PATH="${TOOLCHAIN}/bin:${PATH}"

echo "== 1/7 hardware =="
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. This host has no NVIDIA driver/GPU." >&2
  echo "       Use --device cpu for local work, or rent a GPU instance." >&2
  exit 3
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi -L

echo "== 2/7 uv + Python ${PYTHON_VERSION} =="
mkdir -p "${TOOLCHAIN}/bin"
if [ ! -x "${TOOLCHAIN}/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="${TOOLCHAIN}/bin" sh
fi
uv --version
uv python install "${PYTHON_VERSION}"
uv venv --python "${PYTHON_VERSION}" .venv

echo "== 3/7 dependencies (dev + cuda) =="
# Triton is a Linux-only extra; on other platforms this command still succeeds.
uv pip install --python .venv/bin/python -e ".[dev,cuda]"
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"

echo "== 4/7 environment fingerprint =="
mkdir -p results
.venv/bin/python scripts/check_env.py --device cuda --nvidia-smi --output results/env.json
echo "fingerprint written to results/env.json"

echo "== 4b/7 preflight (fail fast, before the expensive suites) =="
.venv/bin/python scripts/preflight_gpu.py --require-cuda

if [ "${SKIP_TESTS}" -eq 0 ]; then
  echo "== 5/7 CPU test suite =="
  .venv/bin/python -m pytest -m "not gpu" -q
  echo "== 6/7 GPU test suite =="
  .venv/bin/python -m pytest -m gpu -q
else
  echo "== 5/7 tests skipped (--skip-tests) =="
fi

if [ "${WITH_MODEL}" -eq 1 ]; then
  echo "== 7/7 downloading Qwen2-0.5B =="
  .venv/bin/python scripts/download_model.py --repo Qwen/Qwen2-0.5B
fi

if [ "${RUN_BENCH}" -eq 1 ]; then
  bash scripts/run_gpu_benchmarks.sh
fi

cat <<'EOF'

Environment ready. Recommended next steps:

  uv run python -m pytest -m gpu -q                    # re-run GPU tests
  uv run python scripts/run_benchmark.py --config configs/benchmarks/kv_cache_cuda.yaml
  bash scripts/run_gpu_benchmarks.sh                   # all formal benchmarks

Before shutting the instance down:
  * sync source (git push) and results/ (rsync) to your laptop;
  * models/ and .cache/ may be discarded -- they are not part of the deliverable.
EOF
