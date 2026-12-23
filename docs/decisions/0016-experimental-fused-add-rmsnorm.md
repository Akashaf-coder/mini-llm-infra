# 0016 — experimental fused residual-add + RMSNorm (local implementation, GPU validation pending)

**Status**: GPU-validated 2026-12-23; small (~1–2%) gain, within noise; **still disabled by default**.

## Context
After the graph + SDPA prefill + fused projections + shared RoPE + CUDA RMSNorm +
Triton RoPE + fused SwiGLU work, the graph path reached 188.8 ms fixed / 215.7 ms mixed
(Qwen2-0.5B batch 8 output 64, commit 37de22a) and 2.483 ms/decode step GPU work.
The next remaining elementwise opportunity is the per-layer residual add followed by
post-attention RMSNorm.

## Decision
- Add `ModelConfig.fused_add_rmsnorm` (default **False**) and
  `kernels/triton_add_rmsnorm.py`: one Triton kernel returns both
  `residual + attention_out` and its RMSNorm.
- `DecoderLayer` uses it only on CUDA when the flag is true; otherwise the existing
  torch add+norm remains. CPU test covers the flag fallback; a GPU kernel parity test
  is added.
- `bench_serving.py --fused-add-rmsnorm` and `profile_serving.py --fused-add-rmsnorm`
  expose it for the next GPU session; `load_checkpoint` forwards the flag.
- Known limitation: the flag is off by default and no speedup is claimed until the
  GPU parity and serving comparisons run. This local change does not alter any
  previously validated numbers.

## Evidence to collect next
1. `pytest -m gpu -q` (27 GPU-marked tests in current tree).
2. `bench_serving.py --fused-add-rmsnorm` with graph, 5 repeats, compare to the 188.8 /
   215.7 ms figure at 37de22a.
3. `profile_serving.py --fused-add-rmsnorm --cuda-graph` to inspect graph timing.

## Local checks
CPU suite **263 passed**; mypy/ruff clean; `bench_serving` CPU smoke with
`--fused-add-rmsnorm` works through the torch fallback. The new GPU kernel test has not
run on a GPU because the instance was released.


## GPU validation (2026-12-23)

Clean A/B at commit 031d1f4 on RTX 4090 D: fixed 194.4 -> 191.0 ms, mixed 220.8 -> 218.6 ms; graph GPU 2.366 -> 2.357 ms/decode step. GPU tests 27 passed. The gain is too small to enable by default; feature remains opt-in.
