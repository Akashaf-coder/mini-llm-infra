# 0010 — serving benchmark must construct the model with the requested backend

**Status**: accepted 2026-12-17; affected GPU serving data invalidated pending rerun.

## Context

The P0/P1/P2 GPU validation and the 2026-11-19 GPU serving dataset were labelled SDPA /
triton_paged, but `bench_serving` built/load the engine model with eager attention and only
passed `attention_backend` to `InferenceEngine.from_config` after the model existed. The
factory does not replace an existing model, so all those rows actually ran eager and the
CUDA-graph flag was inactive. The HF side was also `attn_implementation="eager"`.

## Decision

- Choose `attention_backend` before model construction in `bench_serving`.
- `load_checkpoint` takes and forwards `attention_backend` to the model builder.
- Assert `model.attention_backend_name == requested` in `bench_serving` and in the new
  `profile_serving.py`.
- Keep the affected raw rows and config labels as provenance, but mark them invalid for
  backend conclusions in an errata; rerun P0 serving / P1 repeat-30 / BF16 before citing
  any SDPA or CUDA-graph serving result.

See `docs/experiments/errata-2026-12-17-serving-backend.md`.


**Follow-up 2026-12-21**: corrected GPU rerun completed after the fix; see docs/experiments/p0-p1-p2-gpu-validation-2026-12-21.md. Clean results show graph 3.24x/2.73x faster than HF, while non-graph SDPA/triton_paged remain 1.15–1.36x slower than HF.
