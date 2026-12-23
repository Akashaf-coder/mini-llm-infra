# Fused residual-add + RMSNorm — GPU validation (RTX 4090 D, 2026-12-23)

Clean result dirs at commit `031d1f4`, `git_dirty=false`; RTX 4090 D, driver
580.105.08, torch 2.15.0+cu132, CUDA 13.2, Triton 3.9.0. `pytest -m gpu -q`: **27
passed** (including the new fused add+RMSNorm parity test). CPU: 263 passed.

Same-run A/B: both runs use the same GPU/code/config (batch 8, output 64, 5 repeats,
`triton_paged + CUDA Graph`, fixed and mixed workloads), differing only in
`--fused-add-rmsnorm`.

| workload | baseline ms | fused add+RMSNorm ms | change |
|---|---:|---:|---:|
| fixed | 194.4 | 191.0 | -1.75% |
| mixed | 220.8 | 218.6 | -1.00% |

CUDA-event graph timing (16 decode steps):

| path | graph_gpu_ms/step |
|---|---:|
| baseline | 2.366 |
| fused add+RMSNorm | 2.357 |

The change is **small (~1–2%) and within run noise**; the GPU work improves only
~0.4%. The feature is correct (parity test passes) but **remains off by default**;
there is no strong reason to enable it automatically. HF in the same runs was
1100.6/1110.6 ms baseline and 1078.9/1101.3 ms for the flag run. Next candidates are
larger graph-internal fusions, not more elementwise micro-optimizations.

Raw: `results/2026-12-23/`.
