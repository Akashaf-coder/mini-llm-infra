# Triton decode kernel: launch-configuration sweep

## Question
Which `BLOCK_N` / `num_warps` / `num_stages` is best for the decode kernel on this GPU,
and how close does it get to the memory bandwidth the KV traffic implies?

## Method
Kernel-only, no model. Each configuration is first checked against the eager reference
(4-ulp fp16 budget, `docs/decisions/0005-fp16-tolerance.md`), then timed with CUDA events
after warmup; median of the repeats is reported. Achieved bandwidth =
`2 * batch * kv_heads * kv_len * head_dim * itemsize / latency`.

## Limitations
- One GPU, one dtype, one head configuration per run; the winner does not transfer
  without re-measuring.
- `GB/s` is a lower bound on real traffic: it ignores the extra reads for `repeat_kv`.
- Configurations that Triton rejects are recorded as rows with `status=error`, not dropped.

## Conclusion
See `summary.csv`; pick the best `block_size`/`num_warps` per sequence length rather than
one global setting, and re-run this script whenever the GPU or the shape changes.
