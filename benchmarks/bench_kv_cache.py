"""Week-2 benchmark: does the KV cache actually help, and by how much?

For every (prompt_len, output_len) pair this script measures three paths with the
*same* weights and dtype:

* ``none``       -- recompute the full prefix each step (reference path);
* ``contiguous`` -- prefill once, decode one token per step against a contiguous cache;
* ``paged``      -- same, but the cache is block-paged and read through a gather.

It reports TTFT (first token), TPOT (mean inter-token latency), E2E, throughput,
theoretical vs allocated KV bytes, and the number of forward tokens per output
token -- the last column is what explains *why* the speedup is not
``O(n)`` in practice.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BenchmarkSuite,
    apply_dtype_arg,
    common_parser,
    configs_from_yaml,
    dtype_label,
    measure_single,
    memory_snapshot,
    suite_name,
)
from mini_llm_infra.cache import build_kv_cache  # noqa: E402
from mini_llm_infra.config import CacheConfig  # noqa: E402
from mini_llm_infra.generation import (  # noqa: E402
    generate_greedy_no_cache,
    generate_greedy_with_cache,
)
from mini_llm_infra.model.transformer import CausalLMModel  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402
from mini_llm_infra.utils.stats import summarize  # noqa: E402
from workloads import kv_cache_matrix  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"
BLOCK_SIZE = 16


def cache_for(backend: str, capacity: int, dtype: torch.dtype, device: str):
    blocks = max(1, (capacity + BLOCK_SIZE - 1) // BLOCK_SIZE)
    if backend == "contiguous":
        config = CacheConfig(
            block_size=BLOCK_SIZE,
            num_blocks=blocks,
            dtype=dtype,
            backend="contiguous",
            device=device,
            max_num_seqs=1,
            max_seq_len=blocks * BLOCK_SIZE,
        )
    else:
        config = CacheConfig(
            block_size=BLOCK_SIZE, num_blocks=blocks, dtype=dtype, backend="paged", device=device
        )
    return config


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("KV cache: no cache vs contiguous vs paged")
    parser.add_argument("--prompt-lens", default=None, help="comma separated, e.g. 128,512")
    parser.add_argument("--output-lens", default=None, help="comma separated, e.g. 32,128")
    parser.add_argument("--backends", default="none,contiguous,paged")
    parser.add_argument("--attention-backend", default="eager")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    model_config, _, _, raw = configs_from_yaml(args.config or DEFAULT_CONFIG)
    dtype = apply_dtype_arg(torch.float32 if device.type != "cuda" else torch.float16, args.dtype)
    model = CausalLMModel(model_config, attention_backend=args.attention_backend, device=device, dtype=dtype)

    prompt_lens = (
        tuple(int(value) for value in args.prompt_lens.split(","))
        if args.prompt_lens
        else ((128, 512) if args.quick else (128, 512, 1024, 2048))
    )
    output_lens = (
        tuple(int(value) for value in args.output_lens.split(","))
        if args.output_lens
        else ((32,) if args.quick else (32, 128, 256))
    )
    backends = [name.strip() for name in args.backends.split(",") if name.strip()]

    config = {
        "experiment": "kv_cache",
        "model": model_config.to_dict(),
        "dtype": dtype_label(dtype),
        "attention_backend": args.attention_backend,
        "backends": backends,
        "prompt_lens": list(prompt_lens),
        "output_lens": list(output_lens),
        "block_size": BLOCK_SIZE,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "seed": args.seed,
        "device": str(device),
        "torch": torch.__version__,
        "config_file": str(args.config or DEFAULT_CONFIG),
    }
    suite = BenchmarkSuite(
        name=suite_name("kv_cache", args),
        config=config,
        device=str(device),
        out_root=args.out_root,
        model_name=raw.get("name", "tiny"),
        dtype=dtype_label(dtype),
        persist=not args.no_write,
    )

    print(f"device={device} dtype={dtype} model={raw.get('name', 'tiny')} params={model.num_parameters()}")
    workloads = kv_cache_matrix(
        prompt_lens=prompt_lens,
        output_lens=output_lens,
        batch_sizes=(1,),
        vocab_size=model_config.vocab_size,
    )
    for workload in workloads:
        prompt_len = workload.requests[0].prompt_len
        output_len = workload.requests[0].max_new_tokens
        capacity = prompt_len + output_len
        kv_bytes = model_config.cache_bytes(capacity, dtype)

        # Warm up kernels and allocator paths before any timing.
        for backend in backends:
            if backend == "none":
                generate_greedy_no_cache(model, workload.requests[0].prompt_token_ids, 2)
            else:
                cache = build_kv_cache(cache_for(backend, capacity, dtype, str(device)), model_config)
                generate_greedy_with_cache(
                    model, cache, workload.requests[0].prompt_token_ids, 2, request_id="warmup"
                )

        for backend in backends:
            for repeat_idx in range(args.repeat):
                if backend == "none":
                    result = generate_greedy_no_cache(
                        model, workload.requests[0].prompt_token_ids, output_len
                    )
                    e2e_ms = result.ttft_ms + sum(result.token_latencies_ms)
                    suite.record(
                        phase="e2e",
                        latency_ms=e2e_ms,
                        ttft_ms=result.ttft_ms,
                        tpot_ms=(sum(result.token_latencies_ms) / len(result.token_latencies_ms))
                        if result.token_latencies_ms
                        else None,
                        tokens_per_sec=result.num_output_tokens / (e2e_ms / 1e3),
                        prompt_len=prompt_len,
                        output_len=output_len,
                        repeat_idx=repeat_idx,
                        cache_backend="none",
                        kv_bytes_theoretical=kv_bytes,
                        kv_bytes_allocated=0,
                        forward_tokens_per_output=result.forward_tokens_per_output_token,
                        peak_memory_bytes=memory_snapshot(str(device)),
                        num_output_tokens=result.num_output_tokens,
                    )
                    continue

                cache_config = cache_for(backend, capacity, dtype, str(device))
                cache = build_kv_cache(cache_config, model_config)
                allocation_ms = measure_single(
                    lambda cache_config=cache_config: build_kv_cache(cache_config, model_config),
                    device=str(device),
                    warmup=1,
                    repeat=3,
                )
                result = generate_greedy_with_cache(
                    model, cache, workload.requests[0].prompt_token_ids, output_len
                )
                itls = result.token_latencies_ms
                decode_ms = sum(itls)
                e2e_ms = (result.prefill_ms or 0.0) + decode_ms
                peak = memory_snapshot(str(device))
                common = {
                    "prompt_len": prompt_len,
                    "output_len": output_len,
                    "repeat_idx": repeat_idx,
                    "cache_backend": backend,
                    "kv_bytes_theoretical": kv_bytes,
                    "kv_bytes_allocated": cache.memory_bytes(),
                    "cache_allocation_ms_median": summarize(allocation_ms)["p50"],
                    "forward_tokens_per_output": result.forward_tokens_per_output_token,
                    "num_output_tokens": result.num_output_tokens,
                    "peak_memory_bytes": peak,
                }
                suite.record(
                    phase="prefill",
                    latency_ms=result.prefill_ms,
                    ttft_ms=result.prefill_ms,
                    tokens_per_sec=prompt_len / ((result.prefill_ms or 1e-9) / 1e3),
                    **common,
                )
                suite.record(
                    phase="decode",
                    latency_ms=decode_ms,
                    tpot_ms=(decode_ms / len(itls)) if itls else None,
                    tokens_per_sec=(len(itls) / (decode_ms / 1e3)) if decode_ms > 0 else None,
                    **common,
                )
                suite.record(
                    phase="e2e",
                    latency_ms=e2e_ms,
                    ttft_ms=result.prefill_ms,
                    tpot_ms=(decode_ms / len(itls)) if itls else None,
                    tokens_per_sec=result.num_output_tokens / (e2e_ms / 1e3),
                    **common,
                )

    notes = f"""# KV cache: does it pay off?

## Question
How much latency and work does a KV cache remove for prompt lengths {list(prompt_lens)}
and output lengths {list(output_lens)}, and how much memory does it cost?

## Method
Tiny random-weight transformer ({raw.get("name", "tiny")}), dtype {dtype_label(dtype)},
eager attention, greedy decoding, batch size 1. Each configuration is repeated
{args.repeat} times after warmup ({args.warmup} runs). No cache, contiguous cache and
paged cache use identical weights and identical prompts.

## Limitations
- Tiny random model: latency is dominated by Python/launch overhead, not by tensor
  cores, so absolute numbers are not comparable with production engines.
- Device is `{device}`; these numbers must not be mixed with CUDA results.
- Paged reads gather pages into a dense tensor first; a varlen paged kernel would
  reduce the decode gap.
- Peak memory is reported from the device counter when available; on CPU it is absent.

## Conclusion
See summary.csv. The `forward_tokens_per_output` column explains the gap: the
uncached path re-processes ~(prompt+output)/2 tokens per generated token while the
cached path processes exactly one.
"""
    directory = suite.finalize(notes)
    _print_table(suite)
    if directory:
        print(f"\nwrote {directory}")
    return 0


def _print_table(suite: BenchmarkSuite) -> None:
    print(f"{'backend':<12}{'prompt':>7}{'output':>7}{'phase':>9}{'p50 ms':>10}{'mean ms':>10}{'tok/s':>9}")
    rows = sorted(
        suite.summary_rows(),
        key=lambda row: (
            row.get("prompt_len", 0),
            row.get("phase", ""),
            row.get("cache_backend", ""),
        ),
    )
    for row in rows:
        print(
            f"{str(row.get('cache_backend')):<12}{row.get('prompt_len'):>7}"
            f"{row.get('output_len'):>7}{str(row.get('phase')):>9}"
            f"{row.get('latency_ms_p50') or 0:>10.2f}{row.get('latency_ms_mean') or 0:>10.2f}"
            f"{row.get('tokens_per_sec_p50') or 0:>9.1f}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
