# Scheduling: serial vs static vs continuous batching

## Question
How do throughput, TTFT, TPOT, tail latency and fairness change when the same
requests run serially, as one static batch, or under continuous batching?

## Method
One tiny random-weight model (tiny), greedy decoding, dtype
float16, device `cuda`. Workloads: ['short-in-short-out', 'long-in-short-out', 'short-in-long-out', 'mixed'].
Requests are submitted at their arrival offsets; modes differ only in admission
policy (same scheduler code). Concurrency levels: [1, 2, 4, 8, 16].

## Limitations
- Static batching is measured with *right-padded* batches, so its prefill cost is
  inflated by padding; that is part of the effect being measured, and
  `padding_waste_tokens` makes it explicit.
- On a tiny model, per-step Python overhead dominates; absolute throughput is not
  representative of a GPU serving stack.
- Left-padding (HF convention) is not used, so results differ from an HF static
  batch baseline by the padding layout.
- No preemption, no chunked prefill: a long prompt can delay admission of short ones.

## Conclusion
See summary.csv. Expect static batching to win throughput when all requests have
the same shape, and continuous batching to win whenever arrival times and lengths
are mixed -- quantified by `e2e_p95`, `fairness_cv` and `ttft_p50`.
