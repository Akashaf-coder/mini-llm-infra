# 0014 — Triton fused RoPE application

**Status**: accepted 2026-12-21

## Decision
`RoPECache.apply_tables` calls `apply_rope_triton` on CUDA. The Triton kernel
uses explicit strides, so q/k views split from the fused qkv GEMM (non-contiguous)
are handled directly; otherwise it returns None and the torch path stays. Cos/sin
are the shared tables already gathered once per forward.

## Evidence
GPU tests 25 pass, including direct and non-contiguous view parity within the
4-ulp fp16 budget; CPU 262 pass. Clean 5-repeat serving at cf4b50b: mixed
238.1 -> 219.4 ms, fixed ~flat (211.1 vs 208.8); graph GPU timing 2.895 -> 2.764
ms/decode step. An initial guard rejected non-contiguous views and silently
left RoPE on torch; fixed and tested.
