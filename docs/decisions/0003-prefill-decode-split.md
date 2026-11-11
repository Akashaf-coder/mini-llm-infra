# 0003 — Prefill and decode are separate forward passes per step

**Status**: accepted (week 4)

## Context
A step can contain both new prompts and decodes. Running them together means either
(a) gather the decode rows into the prefill batch, or (b) run two passes.

## Decision
Two passes per step: one prefill plan, one decode plan, both counted against the
token budget.

## Consequences
* Each pass has one phase, so attention shapes are uniform and masks are simpler.
* A step may issue two kernel launches even when one would do; the cost is visible in
  `engine.stats.prefill_ms/decode_ms` and small relative to a prefill.
* A request prefilled this step decodes on the *next* step. TTFT therefore includes
  one scheduling step, which is reported as measured rather than "fixed" in the
  definition.
