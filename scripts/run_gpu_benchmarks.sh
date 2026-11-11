#!/usr/bin/env bash
# Run every formal GPU benchmark in one pass, in a fixed order.
#
#   bash scripts/run_gpu_benchmarks.sh              # full matrix, 30 repeats
#   REPEAT=10 bash scripts/run_gpu_benchmarks.sh    # quicker pass
#
# Rules enforced here (spec section 9.1):
#   * fingerprint is refreshed immediately before the run;
#   * each experiment writes its own results/<date>/<name>/ directory;
#   * nothing else may run on the GPU during the run -- do not download models
#     or train in parallel.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=".venv/bin/python"
REPEAT="${REPEAT:-30}"
WARMUP="${WARMUP:-10}"
MODEL_CONFIG="${MODEL_CONFIG:-configs/tiny.yaml}"
LOG_DIR="results/$(date +%Y-%m-%d)/logs"
mkdir -p "${LOG_DIR}"

if ! "${PY}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "ERROR: CUDA is not available to PyTorch; run scripts/bootstrap_autodl.sh first" >&2
  exit 3
fi

"${PY}" scripts/check_env.py --device cuda --nvidia-smi --output results/env.json
echo "environment: results/env.json"

run() {
  local name="$1"; shift
  echo "== ${name} =="
  "${PY}" "benchmarks/${name}.py" --device cuda --repeat "${REPEAT}" --warmup "${WARMUP}" \
      --config "${MODEL_CONFIG}" "$@" 2>&1 | tee "${LOG_DIR}/${name}.log" | tail -20
}

# Order matters: correctness-adjacent experiments first, noisy ones last.
run bench_kv_cache --prompt-lens 128,512,1024,2048 --output-lens 32,128,256
run bench_paged_kv
run bench_attention --backends eager,sdpa,triton --seq-lens 128,512,1024,2048
run bench_scheduler --concurrency 1,2,4,8,16
run bench_serving --num-requests 8 --prompt-len 512 --output-len 128

echo
echo "All benchmarks finished. Results:"
find "results/$(date +%Y-%m-%d)" -name summary.csv -print
cat <<'EOF'

Now:
  1. plot:  uv run python scripts/plot_results.py --results-dir results/<date>/<experiment>
  2. copy results/ back to the laptop BEFORE shutting the instance down
  3. do not merge these numbers with Mac CPU/MPS numbers
EOF
