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
FAILED=()

if ! "${PY}" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "ERROR: CUDA is not available to PyTorch; run scripts/bootstrap_autodl.sh first" >&2
  exit 3
fi

"${PY}" scripts/check_env.py --device cuda --nvidia-smi --output results/env.json
echo "environment: results/env.json"

run() {
  local name="$1"; shift
  set +e
  echo "== ${name} =="
  local started
  started=$(date +%s)
  # -u keeps stdout unbuffered and no trailing `tail`: progress must be visible while
  # the experiment runs (a piped `tail` only prints once the process exits, which looks
  # exactly like a hang on a 5-minute benchmark).
  "${PY}" -u "benchmarks/${name}.py" --device cuda --repeat "${REPEAT}" --warmup "${WARMUP}" \
      --config "${MODEL_CONFIG}" "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
  local status=${PIPESTATUS[0]}
  echo "-- ${name} finished in $(( $(date +%s) - started ))s (exit ${status})"
  if [ "${status}" -ne 0 ]; then
    echo "ERROR: ${name} failed; log: ${LOG_DIR}/${name}.log" >&2
    FAILED+=("${name}")
  fi
  return 0
}

# Order matters: correctness-adjacent experiments first, noisy ones last.
# A failing experiment does not stop the rest: a partial dataset is worth more than
# nothing, and the summary at the end lists what failed.
run bench_kv_cache --prompt-lens 128,512,1024,2048 --output-lens 32,128,256
run bench_paged_kv
run bench_attention --backends eager,sdpa,triton --seq-lens 128,512,1024,2048
run bench_paged_decode --backends sdpa,triton_paged --seq-lens 128,512,1024,2048 --batch 8 \
    --block-size 16 --config configs/qwen2_0_5b.yaml
run bench_scheduler --concurrency 1,2,4,8,16
run bench_serving --num-requests 8 --prompt-len 512 --output-len 128

echo
if [ "${#FAILED[@]}" -gt 0 ]; then
  echo "WARNING: ${#FAILED[@]} experiment(s) failed: ${FAILED[*]}" >&2
  echo "         their logs are in ${LOG_DIR}/" >&2
fi
echo "All benchmarks finished (${#FAILED[@]} failed). Results:"
find "results/$(date +%Y-%m-%d)" -name summary.csv -print
cat <<'EOF'

Now:
  1. plot:  uv run python scripts/plot_results.py --results-dir results/<date>/<experiment>
  2. copy results/ back to the laptop BEFORE shutting the instance down
  3. do not merge these numbers with Mac CPU/MPS numbers
EOF

if [ "${#FAILED[@]}" -gt 0 ]; then
  exit 1
fi
