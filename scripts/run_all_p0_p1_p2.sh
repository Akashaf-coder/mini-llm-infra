#!/usr/bin/env bash
# Single-session P0/P1/P2 GPU validation.
#
# Run on the CUDA host from the repository root:
#   bash scripts/run_all_p0_p1_p2.sh
# The script keeps separate result directories and continues after individual
# experiments fail; the GPU test gate must pass before measurements start.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1
PY="${PYTHON:-.venv/bin/python}"
LOG_DIR="${LOG_DIR:-.p0p1p2_logs}"
mkdir -p "$LOG_DIR"
STATUS="$LOG_DIR/status.txt"
: > "$STATUS"
FAIL=0

run_stage() {
    local name="$1"
    shift
    echo "=== $name ==="
    "$@" 2>&1 | tee "$LOG_DIR/$name.log"
    local rc=${PIPESTATUS[0]}
    printf '%s rc=%s\n' "$name" "$rc" >> "$STATUS"
    if [ "$rc" -ne 0 ]; then
        FAIL=1
        echo "stage $name failed (rc=$rc); continuing" >&2
    fi
    return "$rc"
}

echo "session root=$(pwd) python=$PY $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version,utilization.gpu --format=csv,noheader || true

# Gate: do not time anything if numerical parity fails.
if ! run_stage gpu_tests "$PY" -m pytest -m gpu -q --timeout=600; then
    echo "GPU tests failed: results are not valid; stopping before benchmarks" >&2
    exit 1
fi

# P0: sync + fused paged decode. Old 2026-11-19 data is the pre-P0 reference.
run_stage p0_paged_decode "$PY" scripts/run_benchmark.py --config configs/benchmarks/paged_decode_cuda.yaml
if [ -d models/Qwen2-0.5B ]; then
    run_stage p0_serving_sdpa "$PY" scripts/run_benchmark.py --config configs/benchmarks/p0_serving_sdpa_cuda.yaml
    run_stage p0_serving_triton_paged "$PY" scripts/run_benchmark.py --config configs/benchmarks/p0_serving_triton_paged_cuda.yaml
    if [ "${RUN_CUDA_GRAPH:-1}" = "1" ]; then
        run_stage p0_serving_triton_paged_graph "$PY" scripts/run_benchmark.py --config configs/benchmarks/p0_serving_triton_paged_graph_cuda.yaml
    else
        echo "p0_serving_graph skipped: RUN_CUDA_GRAPH=$RUN_CUDA_GRAPH" >> "$STATUS"
    fi
else
    echo "p0_serving skipped: models/Qwen2-0.5B is absent" >> "$STATUS"
fi

# P1: tuning, BF16, repeated serving, batched uncached baseline.
run_stage p1_triton_tuning "$PY" scripts/tune_triton_kernel.py --device cuda --seq-lens 128,1024,4096 \
    --block-n 32,64,128,256 --warps 1,2,4,8 --stages 2 --warmup 20 --repeat 50
run_stage p1_serving_repeat "$PY" scripts/run_benchmark.py --config configs/benchmarks/p1_serving_repeat_cuda.yaml
run_stage p1_batch_kv "$PY" scripts/run_benchmark.py --config configs/benchmarks/p1_batch_kv_cuda.yaml
if [ -d models/Qwen2-0.5B ]; then
    run_stage p1_serving_bf16 "$PY" scripts/run_benchmark.py --config configs/benchmarks/p1_serving_bf16_cuda.yaml
else
    echo "p1_serving_bf16 skipped: models/Qwen2-0.5B is absent" >> "$STATUS"
fi

# P2: chunked prefill and preemption, opt-in scheduler flags.
run_stage p2_chunked_baseline "$PY" scripts/run_benchmark.py --config configs/benchmarks/p2_chunked_baseline_cuda.yaml
run_stage p2_chunked_prefill "$PY" scripts/run_benchmark.py --config configs/benchmarks/p2_chunked_prefill_cuda.yaml
run_stage p2_preemption_baseline "$PY" scripts/run_benchmark.py --config configs/benchmarks/p2_preemption_baseline_cuda.yaml
run_stage p2_preemption "$PY" scripts/run_benchmark.py --config configs/benchmarks/p2_preemption_cuda.yaml

if [ -d results ]; then
    ARCHIVE="results_p0_p1_p2_$(date -u +%Y%m%dT%H%M%SZ).tar.gz"
    tar -czf "$ARCHIVE" results "$LOG_DIR"
    echo "archive: $ARCHIVE"
fi
echo "--- stage status ---"
cat "$STATUS"
if [ "$FAIL" -ne 0 ]; then
    echo "some stages failed; keep the logs/results and inspect $STATUS" >&2
    exit 1
fi
echo "all stages succeeded"
