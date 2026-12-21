# 0015 — fused Triton SwiGLU

**Status**: accepted 2026-12-21

## Decision
MLP.forward passes the contiguous `[*,2*intermediate]` gate/up projection to a
Triton kernel (`kernels/triton_swiglu.py`) that loads both halves and computes
`silu(gate)*up` in one launch. Non-CUDA and non-silu activations use the torch
path. A GPU test checks fused vs torch within the 4-ulp fp16 budget.

## Evidence
Clean 5-repeat serving at 37de22a: fixed 211.1 -> 188.8 ms, mixed 219.4 -> 215.7 ms;
graph GPU timing 2.764 -> 2.483 ms/decode step. GPU tests 26 pass; CPU 262 pass.
