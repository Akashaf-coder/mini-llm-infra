# Attention backends: eager vs SDPA

## Question
For which shapes does PyTorch SDPA beat the naive eager implementation, and does
the answer differ between prefill and decode?

## Method
Kernel-only measurement with random tensors, batch 1,
dtype float16, device `cuda`. Warmup 10, repeat
30; median reported. FLOPs = 2 * 2 * B * H * q_len * kv_len * head_dim.
SDPA dispatch info: {'device': 'cuda', 'dtype': 'float16', 'torch_version': '2.15.0+cu132', 'cuda_flash_available': True, 'cuda_mem_efficient_available': True, 'cuda_math_available': True}.

## Limitations
- Kernel-only: no scheduler, no KV gather, no sampling.
- CPU/MPS results reflect those backends' matmul libraries; they are not CUDA results.
- `eager` materialises the full score matrix, so memory scales as q_len * kv_len;
  large prefill shapes are expected to be memory-bound rather than compute-bound.
- The Triton decode kernel only covers decode; prefill falls back to eager and the
  fallback count is recorded, never silently ignored.

## Conclusion
Read summary.csv per (shape, phase). Do not generalise one shape's winner: decode is
bandwidth-bound and prefill is compute-bound, so the ranking is expected to differ.
