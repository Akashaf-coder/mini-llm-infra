# 0017 — block-level prefix cache (local implementation, CPU-tested)

**Status**: implemented 2026-12-23, opt-in (`enable_prefix_cache=False` by default); GPU benchmark completed 2026-12-23.

## Decision
- `PrefixCache` stores complete blocks keyed by a cryptographic hash of the parent
  key and the exact block token ids. Lookup follows the chain from token zero and
  returns the longest full-block prefix; a partial final block is never shared and
  at least one prompt token is left to prefill (needed for logits).
- `BlockAllocator` gains reference counts (`retain`/`release`/`refcount`). The
  existing direct `free(owner=...)` path keeps its single-owner, double-free and
  wrong-owner checks unchanged.
- `BlockTable` accepts `prefix_blocks`; it holds one reference and releases it with
  the request. The cache holds another reference while an entry is published.
- `PrefixCache.insert` publishes blocks only after the prompt's forward has
  completed (the scheduler registers completed prompts at the next schedule or in
  `finish_request`). Capacity is bounded; eviction is LRU by cache order, and only
  unpinned leaf entries are evicted.
- `SchedulerConfig.enable_prefix_cache` + `prefix_cache_blocks` control the feature.
  It requires the paged backend. Admission subtracts matched token/block budgets,
  reuses the cached block table prefix and only schedules the suffix.
- Stats: `prefix_hits`, `prefix_tokens_reused`, `prefix_blocks_reused`,
  `prefix_blocks_inserted`, `prefix_evictions`.

## Local evidence
- `tests/unit/test_prefix_cache.py`: allocator refcounts, shared block lifetime,
  LRU/leaf eviction, scheduler prefix hit (q_lens and token_starts skip the matched
  prefix), default-off/paged-only validation.
- `tests/integration/test_engine.py::test_prefix_cache_reuses_prompt_and_matches_expected_output`:
  two requests with the same prompt share the same physical prefix block, report
  hit/reuse stats, and produce token-identical outputs to the no-prefix baseline.
- Full CPU suite: **271 passed**; ruff/mypy clean (includes chunked-prefill prefix
  reuse parity, engine.reset cleanup/refcount checks, and scheduler eviction).

## Limits / next
- Only full blocks are cached; no partial-block copy-on-write. No cross-layer
  content verification beyond hash chain.
- Added `benchmarks/bench_prefix_cache.py` and CPU/CUDA configs. GPU 5-repeat run on
  Qwen2-0.5B: wall 378.4 -> 150.5 ms, TTFT 157.5 -> 16.7 ms, 8 hits / 2048 reused
  tokens per repeat. fp32 output parity passes; fp16 exact token parity mismatches
  due to changed prefill shapes; a logits diagnostic showed max |Δlogit| 0.0137 with
  same argmax, and fp32 token parity is exact.


See the GPU validation report: `docs/experiments/prefix-cache-gpu-2026-12-23.md`.
