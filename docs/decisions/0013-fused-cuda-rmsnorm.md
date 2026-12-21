# 0013 — fused CUDA RMSNorm on the decode path

**Status**: accepted 2026-12-21

## Decision
When the input is CUDA and torch has F.rms_norm, RMSNorm.forward uses
`F.rms_norm(x, (hidden_size,), weight.to(dtype), eps)`. CPU (and environments without
the op) keep the explicit float32 reference formula. A GPU test checks the fused
result against the explicit fp16 formula inside the declared 4-ulp tolerance.

## Evidence
Clean b6c1168 5-repeat serving (batch 8, output 64): 208.8 ms fixed / 238.1 ms mixed,
versus 238.4/266.8 before the norm change; HF 821.8/846.4 in the same run. CUDA-event
graph GPU work drops 3.619 -> 2.895 ms/decode step. GPU tests 24, CPU tests 262 pass.
