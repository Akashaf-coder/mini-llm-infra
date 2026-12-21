# Errata: serving benchmark ignored the requested attention backend

**Fixed**: 2026-12-17, commit `d996b3d`.

## What was wrong

`benchmarks/bench_serving.py` constructed the engine model with `attention_backend="eager"`
(or loaded a checkpoint with `load_checkpoint`, whose default backend is eager), then passed
`attention_backend=...` to `InferenceEngine.from_config`. `from_config` only uses that
argument when it creates the model itself; because a model was already passed it did not
replace it. As a result:

- every serving row labelled `sdpa` or `triton_paged` actually ran **eager** attention;
- `--cuda-graph` was silently inactive (the runner requires `triton_paged` + paged cache);
- the HF baseline is built with `attn_implementation="eager"`, so the "both sides fused"
  wording was also wrong.

## Affected artifacts

- `results/2026-12-16/p0_serving_qwen2_*` (single and repeat-5 runs)
- `results/2026-12-16/p1_serving_repeat30*`
- `results/2026-12-16/p1_serving_qwen2_bf16*`
- `results/2026-11-19/serving*` (the v1 GPU serving rows labelled SDPA)
- claims in the P0/P1/P2 report, the v1 report and the serving experiment reports that
  described these as SDPA comparisons.

The raw files and their `attention_backend` config labels are retained untouched for
provenance, but they are **not valid evidence for SDPA/triton_paged/CUDA-graph serving**.
Other experiments are unaffected: `bench_attention`, `bench_kv_cache`, `bench_paged_decode`
and `bench_scheduler` construct their model/backends directly with the requested backend;
CPU serving uses eager on both sides by design.

## Fix

In `bench_serving.py` the attention backend is chosen before the model is built,
`load_checkpoint` accepts and forwards `attention_backend`, the tiny model is built with
the chosen backend, and a runtime assertion rejects a backend mismatch. `profile_serving.py`
uses the same corrected construction.

## Follow-up: corrected rerun completed 2026-12-21

A clean rerun on a new RTX 4090 D is recorded in [p0-p1-p2-gpu-validation-2026-12-21.md](p0-p1-p2-gpu-validation-2026-12-21.md): the graph path is 3.24x faster than HF fixed / 2.73x faster mixed. The invalid rows below remain in `results/2026-12-16/` with this warning.

## Status / next action

Rerun corrected P0 serving (sdpa, triton_paged, triton_paged+cuda-graph), P1 repeat-30 and
BF16 serving on the GPU; the previous CUDA-graph parity test (which builds the model
correctly) remains valid. Until the rerun, no end-to-end serving backend claim is made.
