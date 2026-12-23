# Prefix cache: shared prompt benchmark

Each mode is a fresh engine; one warm request publishes the shared prompt blocks, then `num_requests` new requests with the same shared prefix and distinct suffixes are timed. `prefix_hits`/`prefix_tokens_reused` come from scheduler stats; `effective_prefill_tokens` is the prompt work expected after prefix reuse. Raw data are in `raw.csv`.
