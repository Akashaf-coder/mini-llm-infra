# AGENTS.md — working rules for this repository

Read this before touching code. It encodes the invariants that make the benchmark
numbers meaningful; breaking them silently invalidates published results.

## 1. What this project is

A teaching-grade single-node LLM inference engine (`mini_llm_infra`) with a
controlled benchmark suite. Success = every optimisation has a switchable baseline,
a correctness test, and a reproducible measurement. Success ≠ beating vLLM.

## 2. Golden rules

1. **Correctness before speed.** Run the parity tests before believing any timing.
   * `tests/parity/test_cache_parity.py` — cached vs uncached logits.
   * `tests/parity/test_hf_qwen2.py` — our engine vs Hugging Face (real weights).
2. **One variable per experiment.** If you change two things, split the run.
3. **Never delete a baseline.** `eager` attention and the no-cache path stay.
4. **Never claim an unrun measurement.** If CUDA is unavailable, say so and mark the
   configuration as not run; do not extrapolate.
5. **Failures are data.** Record OOM/error rows instead of dropping them.
6. **No magic constants in core code**: no absolute paths, GPU ids, or model dirs.
7. **CUDA/Triton are optional imports.** `import mini_llm_infra` must work on a Mac
   with no CUDA toolchain. Triton is imported lazily inside the backend factory.
8. **Public tensor interfaces document shape/dtype/device** in their docstrings.
9. **Do not add dependencies** without updating `pyproject.toml` and explaining why.
10. **Do not commit** weights (`models/`), caches (`.cache/`), or traces.

## 3. Layout map

| Path | Owns |
|---|---|
| `src/mini_llm_infra/config.py` | validated immutable configs |
| `src/mini_llm_infra/model/` | transformer, RoPE, adapters |
| `src/mini_llm_infra/cache/` | allocator, block table, contiguous/paged storage |
| `src/mini_llm_infra/kernels/` | eager / SDPA / Triton backends |
| `src/mini_llm_infra/scheduler/` | FCFS admission, serial/static/continuous |
| `src/mini_llm_infra/runner/` | batch assembly, model execution |
| `src/mini_llm_infra/engine.py` | orchestration only |
| `benchmarks/` | experiments + `common.py` result writer |
| `scripts/` | env check, download, benchmark dispatcher, plotting, cloud bootstrap |
| `results/<date>/<experiment>/` | raw.csv, summary.csv, config.yaml, environment.json |

## 4. Commands

```bash
make test          # CPU suite (GPU-marked tests excluded)
make test-gpu      # CUDA host only
make lint          # ruff check
make type          # mypy
make bench-cpu     # Mac CPU experiments -> results/
make env           # environment fingerprint
```

Cloud: `bash scripts/bootstrap_autodl.sh` then `bash scripts/run_gpu_benchmarks.sh`.

## 5. Non-obvious invariants

* `slot = block_id * block_size + (position % block_size)`; `slot_mapping` covers
  **only valid tokens**, in row-major order.
* `AttentionMetadata.kv_lens` is the length **after** this step's write.
* Decode positions are absolute (`kv_len - 1`), never zero-based.
* `BlockTable.append_slots(n)` advances `num_tokens` immediately (reservation, not
  lazy write). A failed step must release blocks through the scheduler.
* Requests are padded **right**; `logit_indices` selects the last real token.
* Static batching deliberately holds blocks until the whole batch drains — do not
  "optimise" that away; it is the effect being measured.
* Cache backends must allocate the *same* total slot count for comparisons.

## 6. Definition of done for a change

- [ ] tests added/updated, `make test` green;
- [ ] `make lint` and `make type` clean;
- [ ] if performance-related: rerun the affected benchmark, keep raw data, update
      `docs/experiments/*.md` with the new numbers and the environment fingerprint;
- [ ] if an interface changed: update `docs/architecture.md` and add a decision record
      under `docs/decisions/`;
- [ ] no new absolute paths, no silently swallowed exceptions.

## 7. Reporting format (for agent turns)

State: what changed and why; files touched; tests actually run and their result;
what was **not** run and why (e.g. no CUDA); known limitations; next step. Never
report a test as passing without having run it.
