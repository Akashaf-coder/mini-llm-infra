# Paged decode attention: gather vs fused Triton kernel

## Question
Does reading the paged cache in place (Triton paged kernel) remove the per-layer
gather cost and beat `cache.read()` + dense attention?

## Method
One layer, batch 8, Qwen2-0.5B attention geometry, block size 16, paged cache with
contiguous per-request blocks.  `sdpa` uses the gather path; `triton_paged` reads the
block table directly.  CUDA-event timing, warmup 10, repeat 30 (configurable).

## Limitations
- Measures one layer; end-to-end serving is a separate experiment.
- The paged kernel still pays a block-table lookup per block and has one program per
  (batch, head); it is not expected to beat a tuned FlashAttention implementation.
- A single GPU/shape configuration; tune with `scripts/tune_triton_kernel.py`.
