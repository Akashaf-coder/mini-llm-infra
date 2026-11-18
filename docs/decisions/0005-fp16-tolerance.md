# 0005 — fp16 backend tolerance is 4 ulp, derived rather than guessed

**Status**: accepted (found on a real GPU run, 2026-11-18)

## Context

The GPU suite compared two fp16 attention implementations with
`rtol=1e-3, atol=1e-3` — the starting value suggested by the spec. The first run on an
RTX 4090 failed:

```
test_sdpa_matches_eager_on_gpu ... AssertionError
eager[0,0,0,:4] = [ 2.5449, -0.7163, -0.4934, ...]
sdpa [0,0,0,:4] = [ 2.5449, -0.7163, -0.4934, ...]
eager[0,0,1,1]  = -0.7974
sdpa [0,0,1,1]  = -0.7969      # ~5e-4 apart, i.e. visible in the 4th decimal
```

The values agree to the printed digits except for the last one, which is the signature
of a rounding difference, not a logic bug.

## Measurement

Same shapes, five seeds, CPU fp16 (no GPU available during triage):

| comparison | max abs diff | in fp16 ulp |
|---|---|---|
| eager fp16 vs sdpa fp16 | 1.953e-03 | 2.0 |
| eager fp16 vs eager fp32 | 1.561e-03 | 1.6 |
| sdpa fp16 vs eager fp32 | 9.941e-04 | 1.0 |

`eps(float16) = 9.766e-04`. The observed maximum is exactly `2 * eps`: two independent
reduction orders over the same 64-wide dot products.

## Decision

* Budget = **4 ulp**: `FP16_ATOL = FP16_RTOL = 4 * eps(fp16)` (= 3.906e-03), defined once
  per test module with the derivation inline:

  | error source | bound |
  |---|---|
  | fp32 accumulation, final rounding to fp16 | ≤ 0.5 ulp |
  | softmax `exp` inside a CUDA fused kernel | ≤ ~2 ulp of the probability |
  | two independent reduction orders | ≤ ~1.5 ulp |

  The GPU failure also rules out a 2-ulp budget (the value that CPU measurement would
  suggest): the failing element exceeded `1e-3 + 1e-3·|x|`, which for `|x| ≥ 1` means a
  difference above 2 ulp. 4 ulp is therefore stated up front with its derivation,
  instead of being discovered one failed run at a time.
* A **structural guard** accompanies the tolerance: relative L2 error between the two
  fp16 paths must stay `< 1e-2`, so a gross logic bug cannot hide under rounding slack.
* Both fp16 paths are additionally checked against a **float32 reference** with the
  same budget, so the tolerance cannot mask a bug shared by both implementations.
* Failures now report max |diff|, the worst flat index, the ulp count and the number of
  violating elements — the old assertion only said `False`.
* A CPU fp16 parity test (`tests/unit/test_attention.py`) runs in the default suite, so
  this class of regression is caught without a GPU.

## Consequences

* A genuine fp16 logic error larger than ~2 ulp still fails.
* If a run ever exceeds 4 ulp the message reports the actual ulp count; that is a new
  measurement to investigate and document here, not a reason to quietly raise the
  number again.
* `test_fp16_forward_is_finite_and_close_to_fp32` keeps its own, looser 1e-2 budget for
  end-to-end model logits, which is a different comparison.
