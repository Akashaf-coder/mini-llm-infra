# 0011 — fused QKV/MLP projections and SDPA prefill fallback

**Status**: accepted 2026-12-21 (measured on RTX 4090 D)

## Context
The graph-enabled serving path is dominated by GPU work (3.919 ms/step after these
changes). The non-graph `triton_paged` prefill fallback was still eager SDPA, hurting
TTFT, and decode launched three q/k/v GEMMs plus gate/up GEMMs per layer.

## Decision
- `TritonPagedAttentionBackend.forward(q_len>1)` falls back to SDPA, not eager.
- `Attention` and `MLP` cache `torch.cat` weights (plain attributes, not
  parameters/buffers) and run one `F.linear` for qkv and one for gate/up. The
  original q/k/v/gate/up parameters and state_dict/HF names stay intact; caches are
  invalidated by parameter `_version`, device or dtype.
- Remove the `ModelRunner` <-> `_DecodeGraph` reference cycle; old CUDA graphs are
  released immediately when a benchmark repeat replaces the engine.
- `profile_serving.py` adds a CUDA-event graph timing pass (graph GPU vs sampler wall).

## Evidence
- CPU parity (cache parity + HF Qwen2) passes; GPU tests 23 pass (including new SDPA
  prefill fallback parity).
- Clean 5-repeat serving: 285.2/327.0 -> 276.7/311.4 (prefill SDPA) -> 264.2/294.3 ms
  (fusion), fixed/mixed; HF 840.5/847.5 in final run.
- Graph timing: 4.219 -> 3.919 ms/decode step GPU work; sampling wall 3.199 ms,
  residual -0.720 ms due overlap.

## Limits / next
The changes are measured on one 4090 D with separate (not interleaved) runs; HF
numbers vary ~10%. Remaining decode time is graph-internal GPU work; next candidates
are further kernel fusion (RMSNorm/residual, QKV+RoPE) or prefill improvements.
