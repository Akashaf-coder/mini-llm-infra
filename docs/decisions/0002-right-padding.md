# 0002 — Right-padded prefill batches instead of packed sequences

**Status**: accepted (week 4), with measured cost

## Context
vLLM packs all prefill tokens of a batch into one flat sequence (no padding) and
uses varlen kernels. Packed batches need segment-aware attention masks and varlen
kernels; padded batches need nothing special.

## Decision
Right-pad each prefill batch to `max(prompt_len)`. `q_lens`/`kv_lens` describe the
real extent, and `token_indices` keeps padding out of the KV cache.

## Consequences
* Mixed-length batches waste FLOPs; the waste is counted (`padding_waste_tokens`)
  and reported in every scheduler/serving experiment.
* Positions stay `0..q_len-1` per row, so RoPE needs no adjustment and decode
  positions remain `kv_len-1`.
* Left padding is not used: it would break position semantics unless every backend
  handled offsets.
