# Prefix-cache shared-system-prompt benchmark — RTX 4090 D, 2026-12-23

Clean result dirs at commit `53c18ea`, `git_dirty=false`; RTX 4090 D, driver
580.105.08, torch 2.15.0+cu132, CUDA 13.2, Triton 3.9.0. GPU tests: 27 passed.

## Workload

Qwen2-0.5B, fp16, batch 8, shared system prefix 256 tokens, per-request unique
suffix 32 tokens, output 32 tokens, block size 16, `triton_paged + CUDA Graph`.
Each repeat starts a fresh engine, warms one request to publish the prefix blocks,
then measures 8 new requests sharing that prefix (`repeat=5`). `prefix_cache_blocks`
= 16 (one full prompt prefix). Cache off uses the same engine settings.

## Results (5-repeat medians)

| mode | wall ms | TTFT ms | output tok/s | prefix_hits | reused tokens |
|---|---:|---:|---:|---:|---:|
| prefix cache off | 378.4 | 157.5 | 676.5 | 0 | 0 |
| prefix cache on | **150.5** | **16.7** | **1701.4** | 8 | 2048 |

On-path vs off: **2.51x lower wall latency, 9.43x lower TTFT**, throughput
**2.51x higher**; each request reused 256 prompt tokens (8 hits, 2048 tokens
reused per repeat). This is expected from skipping the 256-token prefill compute;
the actual reused block count is reported in the raw CSV.

## Important caveat: fp16 token parity

The benchmark's exact greedy-token parity check recorded a mismatch for the fp16
run (`status=error`, error `prefix cache changed greedy output tokens`). The same
full-size workload in **fp32** (`prefix_cache_qwen2_fp32_parity/`, one repeat)
passed output parity: off 517.5 ms / TTFT 226.9 ms → on 199.6 ms / TTFT 26.1 ms,
8 hits, 2048 tokens reused. CPU fp32 engine tests also confirm token identity
(`tests/integration/test_engine.py`). The fp16 difference is consistent with
different prefill query shapes (288-token no-prefix prefill vs 32-token suffix
prefill with 256 cached tokens) changing floating-point reduction order; it is
not shown to be cache corruption. Do not claim fp16 bit/token identity; use
fp32 when exact token parity is required, or record fp16 parity separately.

## Reproduction / artifacts

```bash
# saved fp16 benchmark (5 repeats)
.venv/bin/python scripts/run_benchmark.py --config configs/benchmarks/prefix_cache_cuda.yaml
# fp32 parity check (1 repeat)
.venv/bin/python benchmarks/bench_prefix_cache.py --device cuda \
  --hf-path models/Qwen2-0.5B --dtype float32 --num-requests 8 \
  --shared-prefix-len 256 --suffix-len 32 --output-len 32 --block-size 16 \
  --attention-backend triton_paged --cuda-graph --repeat 1 \
  --experiment-name prefix_cache_qwen2_fp32_parity
```

Raw: `results/2026-12-23/prefix_cache_qwen2_shared256/` and
`results/2026-12-23/prefix_cache_qwen2_fp32_parity/`.
