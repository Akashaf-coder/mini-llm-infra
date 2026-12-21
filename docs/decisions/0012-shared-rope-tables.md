# 0012 — share RoPE cos/sin tables across attention layers

**Status**: accepted 2026-12-21

## Decision
`CausalLMModel.forward` calls `RoPECache.tables(positions, dtype)` once and passes the
same cos/sin tensors to every `DecoderLayer`/`Attention`; `RoPE.apply_tables` applies
them. The existing `RoPE.apply` stays for direct API compatibility. Position validation
also happens once per forward instead of twice per layer.

## Why
Per-layer `RoPE.apply` did two `index_select`+dtype-cast gathers and one
`int(positions.max())` host check per layer (48 gathers + 48 sync checks for 24 Qwen2
layers per decode step). The table is identical across layers.

## Evidence
CPU 262 tests and HF Qwen2 parity pass; GPU tests 23 pass. Clean 5-repeat serving at
`c31d0bd`: 264.2/294.3 -> 238.4/266.8 ms fixed/mixed; graph GPU time 3.919 -> 3.619
ms/step. Remaining decode cost is graph-internal GPU work.
