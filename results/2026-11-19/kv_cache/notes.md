# KV cache: does it pay off?

## Question
How much latency and work does a KV cache remove for prompt lengths [128, 512, 1024, 2048]
and output lengths [32, 128, 256], and how much memory does it cost?

## Method
Tiny random-weight transformer (tiny), dtype float16,
eager attention, greedy decoding, batch size 1. Each configuration is repeated
30 times after warmup (10 runs). No cache, contiguous cache and
paged cache use identical weights and identical prompts.

## Limitations
- Tiny random model: latency is dominated by Python/launch overhead, not by tensor
  cores, so absolute numbers are not comparable with production engines.
- Device is `cuda`; these numbers must not be mixed with CUDA results.
- Paged reads gather pages into a dense tensor first; a varlen paged kernel would
  reduce the decode gap.
- Peak memory is reported from the device counter when available; on CPU it is absent.

## Conclusion
See summary.csv. The `forward_tokens_per_output` column explains the gap: the
uncached path re-processes ~(prompt+output)/2 tokens per generated token while the
cached path processes exactly one.
