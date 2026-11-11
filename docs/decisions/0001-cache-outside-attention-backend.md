# 0001 — The KV cache lives outside the attention backend

**Status**: accepted (week 2)

## Context
The spec's `AttentionBackend.forward` signature takes `cache_view` and `metadata`,
which invites each kernel to implement cache reads itself. Three kernels would then
have three mapping implementations, and a paged-KV bug could hide inside a kernel
comparison.

## Decision
`model/attention.py` performs `cache.write` and `cache.read` and passes dense
`k`/`v` tensors to the backend. The backend interface is
`forward(q, k, v, *, metadata, scale)`.

## Consequences
* Swapping `eager → sdpa` changes exactly one variable, so week-5 numbers compare
  kernels, not storage code.
* Every backend gets the same masking metadata and is tested against `eager`.
* The paged gather is visible and measurable in one place (`cache/paged.py`) rather
  than duplicated per kernel.
* A future varlen paged kernel must instead receive slot metadata — that is a
  documented extension point (`docs/roadmap.md`), not a v1 requirement.
