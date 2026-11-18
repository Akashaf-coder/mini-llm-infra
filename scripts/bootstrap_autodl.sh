#!/usr/bin/env bash
# Bootstrap a CUDA host (AutoDL or any Linux + NVIDIA box) for mini-llm-infra.
#
#   bash scripts/bootstrap_autodl.sh                  # install, fingerprint, preflight, tests
#   bash scripts/bootstrap_autodl.sh --mirror cn      # + HuggingFace/PyPI/Python mirrors (mainland China)
#   bash scripts/bootstrap_autodl.sh --setup-only     # install only (works in AutoDL 无卡模式)
#   bash scripts/bootstrap_autodl.sh --with-model     # also download Qwen2-0.5B (1 GB)
#   bash scripts/bootstrap_autodl.sh --bench          # ... then run every GPU benchmark
#   bash scripts/bootstrap_autodl.sh --dry-run        # print the plan, change nothing
#
# Design notes:
#  * never touches a system Python; everything lives in ./.venv and ./.toolchain;
#  * the fingerprint is written before any measurement, because a result without
#    an environment is not a result;
#  * preflight runs before the test suites, so a broken image fails in seconds;
#  * --setup-only exists for the GPU-less "no-card" mode of rental platforms, where
#    installing and downloading is cheap but CUDA is not available yet.
set -euo pipefail

cd "$(dirname "$0")/.."
REPO_ROOT="$(pwd)"

SKIP_TESTS=0
WITH_MODEL=0
RUN_BENCH=0
SETUP_ONLY=0
DRY_RUN=0
MIRROR=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --skip-tests) SKIP_TESTS=1 ;;
    --with-model) WITH_MODEL=1 ;;
    --bench) RUN_BENCH=1 ;;
    --setup-only) SETUP_ONLY=1; SKIP_TESTS=1 ;;
    --mirror=cn) MIRROR="cn" ;;
    --mirror)
      # Accept both "--mirror cn" and "--mirror=cn".
      shift
      [ "$#" -gt 0 ] || { echo "--mirror needs a value (cn)" >&2; exit 2; }
      MIRROR="$1"
      ;;
    --dry-run) DRY_RUN=1 ;;
    -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
TOOLCHAIN="${REPO_ROOT}/.toolchain"
export UV_PYTHON_INSTALL_DIR="${TOOLCHAIN}/python"
export UV_CACHE_DIR="${TOOLCHAIN}/cache"
export PATH="${TOOLCHAIN}/bin:${PATH}"

run() {
  if [ "${DRY_RUN}" -eq 1 ]; then
    printf '  [dry-run] %s\n' "$*"
  else
    "$@"
  fi
}

if [ "${MIRROR}" = "cn" ]; then
  # Mainland-China mirrors. Existing environment variables always win, so a host
  # that already has (say) its own HF mirror keeps it.
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  export UV_PYTHON_INSTALL_MIRROR="${UV_PYTHON_INSTALL_MIRROR:-https://mirror.nju.edu.cn/github-release/astral-sh/python-build-standalone/}"
  export UV_DEFAULT_INDEX="${UV_DEFAULT_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
  export UV_INDEX_URL="${UV_INDEX_URL:-${UV_DEFAULT_INDEX}}"
  echo "== mirrors enabled =="
  echo "  HF_ENDPOINT=${HF_ENDPOINT}"
  echo "  UV_PYTHON_INSTALL_MIRROR=${UV_PYTHON_INSTALL_MIRROR}"
  echo "  UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX}"
fi

echo "== 1/7 hardware =="
if [ "${DRY_RUN}" -eq 1 ]; then
  echo "  [dry-run] would require nvidia-smi and print GPU/driver/memory"
elif ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. This host has no NVIDIA driver/GPU." >&2
  echo "       Use --setup-only in the platform's no-GPU mode, or --device cpu locally." >&2
  exit 3
else
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  nvidia-smi -L
fi

echo "== 2/7 uv + Python ${PYTHON_VERSION} =="
mkdir -p "${TOOLCHAIN}/bin"
if [ "${DRY_RUN}" -eq 1 ] || [ ! -x "${TOOLCHAIN}/bin/uv" ]; then
  if [ "${DRY_RUN}" -eq 1 ]; then
    echo "  [dry-run] would install uv into ${TOOLCHAIN}/bin"
  else
    curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR="${TOOLCHAIN}/bin" sh
  fi
fi
run uv --version
run uv python install "${PYTHON_VERSION}"
# Never re-create an existing venv: `uv venv` prompts (and then wipes torch) when
# `.venv` is present, which re-downloads 2.5 GB and blocks forever without a TTY.
if [ -x .venv/bin/python ]; then
  echo "  reusing existing .venv ($(.venv/bin/python -V 2>&1))"
else
  run uv venv --python "${PYTHON_VERSION}" .venv
fi

echo "== 3/7 dependencies (dev + cuda) =="
if [ "${MIRROR}" != "cn" ] && [ -z "${UV_DEFAULT_INDEX:-}" ] && [ -z "${UV_INDEX_URL:-}" ]; then
  echo "  NOTE: no package mirror configured. From mainland China this step downloads"
  echo "        ~2.5 GB from pypi.org; cancel (Ctrl-C) and re-run with --mirror cn if slow."
fi
# Triton is a Linux-only extra; on other platforms this command still succeeds.
run uv pip install --python .venv/bin/python -e ".[dev,cuda]"
if [ "${DRY_RUN}" -eq 0 ]; then
  .venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available())"
fi

if [ "${SETUP_ONLY}" -eq 1 ]; then
  echo "== 4/7 setup-only: skipping fingerprint, preflight, tests and benchmarks =="
  if [ "${WITH_MODEL}" -eq 1 ]; then
    run .venv/bin/python scripts/download_model.py --repo Qwen/Qwen2-0.5B
  fi
  cat <<'EOF'

Setup complete. Switch the instance to a GPU machine (or enable the GPU), then run:

  bash scripts/bootstrap_autodl.sh --with-model    # fingerprint + preflight + tests
  REPEAT=30 bash scripts/run_gpu_benchmarks.sh

Or, if you already have the GPU now:

  bash scripts/bootstrap_autodl.sh --skip-tests --with-model
  REPEAT=30 bash scripts/run_gpu_benchmarks.sh
EOF
  exit 0
fi

echo "== 4/7 environment fingerprint =="
mkdir -p results
run .venv/bin/python scripts/check_env.py --device cuda --nvidia-smi --output results/env.json
if [ "${DRY_RUN}" -eq 0 ]; then
  echo "fingerprint written to results/env.json"
fi

echo "== 4b/7 preflight (fail fast, before the expensive suites) =="
run .venv/bin/python scripts/preflight_gpu.py --require-cuda

if [ "${SKIP_TESTS}" -eq 0 ]; then
  echo "== 5/7 CPU test suite =="
  run .venv/bin/python -m pytest -m "not gpu" -q
  echo "== 6/7 GPU test suite =="
  run .venv/bin/python -m pytest -m gpu -q
else
  echo "== 5/7 tests skipped (--skip-tests) =="
fi

if [ "${WITH_MODEL}" -eq 1 ]; then
  echo "== 7/7 downloading Qwen2-0.5B =="
  run .venv/bin/python scripts/download_model.py --repo Qwen/Qwen2-0.5B
fi

if [ "${RUN_BENCH}" -eq 1 ]; then
  run bash scripts/run_gpu_benchmarks.sh
fi

cat <<'EOF'

Environment ready. Recommended next steps:

  uv run python -m pytest -m gpu -q                    # re-run GPU tests
  uv run python scripts/run_benchmark.py --config configs/benchmarks/kv_cache_cuda.yaml
  bash scripts/run_gpu_benchmarks.sh                   # all formal benchmarks

Before shutting the instance down, copy the evidence out (this is the step people
forget):
  tar czf results.tar.gz results/
  # from your laptop:
  scp -r root@<host>:/root/autodl-tmp/mini-llm-infra/results/ ./results/
EOF
