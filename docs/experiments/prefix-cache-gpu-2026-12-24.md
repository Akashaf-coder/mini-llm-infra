# Prefix-cache shared-prefix benchmark — corrected (RTX 4090 D, 2026-12-24)

Clean result dirs at commit `539c40c` + benchmark pool fix, RTX 4090 D, driver
580.105.08, torch 2.15.0+cu132, CUDA 13.2, Triton 3.9.0, fp16 unless noted.
Qwen2-0.5B, batch 8, unique suffix 32 tokens, output 32 tokens, block size 16,
`triton_paged + CUDA Graph`. One warm request publishes the shared prefix; each
repeat uses a fresh engine and measures 8 new requests whose shared prefix is
already cached.

## Erratum: 2026-12-23 preliminary numbers invalid

The first benchmark sized the physical block pool as `shared_blocks + N * suffix_blocks`
(only enough when the prefix is shared). The no-cache baseline needs the full
prompt per request, so it was throttled and serialized. That made the prefix-cache
gain look far larger (wall 378.4→150.5 ms, TTFT 157.5→16.7 ms) than it is. The pool
now reserves `N * (shared_blocks + per_request_blocks) + 4` blocks for both modes.
Old dirs carry `INVALID.md`; use the `_poolfix` dirs.

## Corrected results (medians)

| shared prefix | mode | wall ms | TTFT ms | output tok/s | hits / reused per repeat |
|---:|---|---:|---:|---:|---:|
| 128 | off | 146.0 | 16.6 | 1752.9 | 0 / 0 |
| 128 | on | 150.6 | 21.4 | 1700.2 | 8 / 1024 |
| 256 | off | 152.7 | 18.8 | 1675.9 | 0 / 0 |
| 256 | on | **151.3** | **17.0** | 1691.7 | 8 / 2048 |
| 512 | off | 178.7 | 32.6 | 1432.3 | 0 / 0 |
| 512 | on | **164.6** | **17.3** | 1554.9 | 8 / 4096 |
| 256, cache cap 8 blocks | off | 152.5 | 18.6 | 1678.8 | 0 / 0 |
| 256, cache cap 8 blocks | on | 153.1 | 17.8 | 1671.6 | 8 / 1024 |

- 256-token prefix: TTFT -9.6%, wall -0.9% (5 repeats).
- 512-token prefix: TTFT -46.9%, wall -7.9% (3 repeats).
- 128-token prefix: prefix cache is **slower** (TTFT +29%, wall +3.2%): the
  shared prefill is too short to amortize the paged-prefill path; do not enable
  prefix caching universally.
- Capacity-8 run only caches the first 128 tokens, so reused tokens halve and
  TTFT improvement shrinks to ~4%; wall is flat/slightly worse. It does not show
  a leak or over-reuse.
- With output length 32, decode dominates wall time, so the large prefill saving
  does not translate into a proportional end-to-end win. Use longer outputs or
  shorter outputs to see the expected tradeoff.

## Parity

The full-size **fp32** corrected-pool run (one repeat) passes exact output token
parity: off 241.3 ms / TTFT 57.1 ms → on 195.3 ms / TTFT 25.3 ms, 8 hits and 2048
reused tokens. fp16 exact greedy-token parity still records a mismatch over 32
tokens; a first-token logits diagnostic found max |Δlogit| 0.0137, mean 0.00214,
and identical argmax/top-5. This is consistent with a changed fp16 prefill reduction
order, not cache corruption. Do not claim fp16 token identity; use fp32 for exact
parity checks.

Raw: `results/2026-12-24/prefix_cache_*_poolfix/`.
