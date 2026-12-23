"""Prefix-cache benchmark: shared system prompt, cache off vs on (CPU or GPU).

A warm-up request publishes the shared prompt blocks; the measured batch has
new requests with the same shared prefix and distinct suffixes.  Both modes run
from fresh engines with the same model, cache geometry and scheduler budgets.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BenchmarkSuite,
    apply_dtype_arg,
    common_parser,
    configs_from_yaml,
    dtype_label,
    suite_name,
)
from mini_llm_infra.config import CacheConfig, SchedulerConfig  # noqa: E402
from mini_llm_infra.engine import InferenceEngine  # noqa: E402
from mini_llm_infra.model.adapters.qwen2 import load_checkpoint  # noqa: E402
from mini_llm_infra.model.transformer import CausalLMModel  # noqa: E402
from mini_llm_infra.request import GenerateRequest, SamplingParams  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402


class PrefixWorkload:
    def __init__(
        self, prefix: list[int], suffix_len: int, output_len: int, count: int, seed: int, vocab: int
    ):
        self.prefix = prefix
        self.suffix_len = suffix_len
        self.output_len = output_len
        self.count = count
        self.seed = seed
        self.vocab = vocab

    def suffix(self, index: int, tag: int) -> list[int]:
        rng = np.random.default_rng(self.seed * 100003 + index * 1009 + tag)
        return rng.integers(1, self.vocab, size=self.suffix_len).tolist()

    def prompt(self, index: int, tag: int = 0) -> list[int]:
        return self.prefix + self.suffix(index, tag)


def _make_engine(
    model,
    model_config,
    *,
    num_requests: int,
    shared_blocks: int,
    suffix_len: int,
    output_len: int,
    block_size: int,
    enable_prefix_cache: bool,
    prefix_cache_blocks: int,
    device,
    dtype,
    use_cuda_graph: bool,
):
    shared_prefix_tokens = shared_blocks * block_size
    per_req_blocks = -(-(suffix_len + output_len + 4) // block_size)
    # Size the pool for the no-cache baseline: every request may need its own
    # full prompt prefix plus suffix/output blocks.  Sizing for the cached path
    # would throttle the baseline and exaggerate the prefix-cache win.
    num_blocks = num_requests * (shared_blocks + per_req_blocks) + 4
    cache_config = CacheConfig(
        block_size=block_size,
        num_blocks=num_blocks,
        dtype=dtype,
        backend="paged",
        device=str(device),
    )
    scheduler_config = SchedulerConfig(
        max_num_seqs=num_requests,
        max_num_batched_tokens=max(2048, (shared_prefix_tokens + suffix_len) * num_requests),
        enable_prefix_cache=enable_prefix_cache,
        prefix_cache_blocks=prefix_cache_blocks,
    )
    engine = InferenceEngine.from_config(
        model_config,
        cache_config,
        scheduler_config,
        model=model,
        use_cuda_graph=use_cuda_graph,
    )
    return engine


def _run_batch(engine, workload: PrefixWorkload, *, tag: int, count: int, total: int):
    requests = [
        GenerateRequest(
            prompt=workload.prompt(total + i, tag=tag),
            sampling_params=SamplingParams(max_new_tokens=workload.output_len),
            request_id=f"p{tag}-{total + i}",
        )
        for i in range(count)
    ]
    before = dict(engine.scheduler.stats)
    started = time.perf_counter()
    outputs = engine.generate(requests)
    wall = (time.perf_counter() - started) * 1e3
    stats = {key: engine.scheduler.stats[key] - before.get(key, 0) for key in engine.scheduler.stats}
    tokens = sum(len(out.output_token_ids) for out in outputs)
    ttfts = [out.metrics.ttft_ms for out in outputs if out.metrics.ttft_ms is not None]
    tpots = [out.metrics.tpot_ms for out in outputs if out.metrics.tpot_ms is not None]
    return {
        "wall_ms": wall,
        "tokens": tokens,
        "ttft_ms": float(np.median(ttfts)) if ttfts else None,
        "tpot_ms": float(np.median(tpots)) if tpots else None,
        "stats": stats,
        "tokens_by_request": {out.request_id: out.output_token_ids for out in outputs},
    }


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("Prefix cache: shared system prompt, cache off vs on")
    parser.add_argument("--hf-path", default=None)
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--shared-prefix-len", type=int, default=256)
    parser.add_argument("--suffix-len", type=int, default=32)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--prefix-cache-blocks", type=int, default=None)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    dtype = apply_dtype_arg(torch.float32 if device.type != "cuda" else torch.float16, args.dtype)
    attention_backend = args.attention_backend or ("sdpa" if device.type == "cuda" else "eager")
    if args.shared_prefix_len % args.block_size != 0:
        raise ValueError(
            f"shared-prefix-len {args.shared_prefix_len} must be a multiple of block-size {args.block_size}"
        )
    if args.hf_path:
        model, _adapter, _tokenizer = load_checkpoint(
            args.hf_path,
            device=str(device),
            dtype=dtype,
            attention_backend=attention_backend,
        )
        model_config = model.config
        model_name = Path(args.hf_path).name
    else:
        model_config, _, _, raw = configs_from_yaml(args.config)
        if args.cuda_graph or attention_backend in ("triton", "triton_paged"):
            # A build-time backend is only useful with a real/current config; tiny CPU defaults to eager.
            pass
        model = CausalLMModel(model_config, attention_backend=attention_backend, device=device, dtype=dtype)
        model_name = raw.get("name", "tiny")
    model.eval()
    shared_blocks = args.shared_prefix_len // args.block_size
    prefix_cache_blocks = args.prefix_cache_blocks or shared_blocks

    rng = np.random.default_rng(args.seed + 1)
    prefix = rng.integers(1, model_config.vocab_size, size=args.shared_prefix_len).tolist()
    workload = PrefixWorkload(
        prefix, args.suffix_len, args.output_len, args.num_requests, args.seed, model_config.vocab_size
    )

    config = {
        "experiment": "prefix_cache",
        "model": model_config.to_dict(),
        "model_name": model_name,
        "dtype": dtype_label(dtype),
        "device": str(device),
        "attention_backend": attention_backend,
        "cuda_graph": args.cuda_graph,
        "num_requests": args.num_requests,
        "shared_prefix_len": args.shared_prefix_len,
        "suffix_len": args.suffix_len,
        "output_len": args.output_len,
        "block_size": args.block_size,
        "prefix_cache_blocks": prefix_cache_blocks,
        "warmup_requests": 1,
        "repeat": args.repeat,
        "seed": args.seed,
    }
    suite = BenchmarkSuite(
        name=suite_name("prefix_cache", args),
        config=config,
        device=str(device),
        out_root=args.out_root,
        model_name=model_name,
        dtype=dtype_label(dtype),
        persist=not args.no_write,
    )
    print(
        f"device={device} dtype={dtype} model={model_name} attention={attention_backend} "
        f"shared_prefix={args.shared_prefix_len} suffix={args.suffix_len} batch={args.num_requests}"
    )

    all_outputs: dict[str, dict[str, list[int]]] = {"off": {}, "on": {}}
    for repeat_idx in range(args.repeat):
        for mode in ("off", "on"):
            engine = _make_engine(
                model,
                model_config,
                num_requests=args.num_requests,
                shared_blocks=shared_blocks,
                suffix_len=args.suffix_len,
                output_len=args.output_len,
                enable_prefix_cache=mode == "on",
                prefix_cache_blocks=prefix_cache_blocks,
                device=device,
                dtype=dtype,
                use_cuda_graph=args.cuda_graph,
                block_size=args.block_size,
            )
            # Warm/prefill one request so its published prompt blocks can be reused.
            warm = GenerateRequest(
                prompt=workload.prompt(args.num_requests + 100, tag=1),
                sampling_params=SamplingParams(max_new_tokens=1),
                request_id=f"warm-{repeat_idx}-{mode}",
            )
            engine.generate([warm])
            result = _run_batch(engine, workload, tag=repeat_idx, count=args.num_requests, total=0)
            stats = result["stats"]
            reused_per_request = stats.get("prefix_tokens_reused", 0) / args.num_requests
            effective_prompt = args.shared_prefix_len + args.suffix_len - reused_per_request
            suite.record(
                phase="prefix_cache",
                backend="prefix-cache-on" if mode == "on" else "prefix-cache-off",
                label=f"{mode}-r{repeat_idx}",
                repeat_idx=repeat_idx,
                latency_ms=result["wall_ms"],
                tokens_per_sec=result["tokens"] / (result["wall_ms"] / 1e3) if result["wall_ms"] else None,
                ttft_ms=result["ttft_ms"],
                tpot_ms=result["tpot_ms"],
                prefix_hits=stats.get("prefix_hits", 0),
                prefix_tokens_reused=stats.get("prefix_tokens_reused", 0),
                prefix_blocks_reused=stats.get("prefix_blocks_reused", 0),
                prefix_blocks_inserted=stats.get("prefix_blocks_inserted", 0),
                prefix_evictions=stats.get("prefix_evictions", 0),
                effective_prefill_tokens=effective_prompt,
            )
            all_outputs[mode].update(result["tokens_by_request"])
            print(
                f"  repeat={repeat_idx} {mode:<3} wall={result['wall_ms']:.1f}ms "
                f"ttft={result['ttft_ms']:.1f} prefix_hits={stats.get('prefix_hits', 0)} "
                f"reused={stats.get('prefix_tokens_reused', 0)}"
            )

    parity = all_outputs["off"] == all_outputs["on"]
    if not parity:
        suite.record_failure(
            "prefix cache changed greedy output tokens", phase="prefix_cache", backend="parity"
        )
    print(f"  output parity: {'ok' if parity else 'MISMATCH'}")

    directory = suite.finalize(
        "# Prefix cache: shared prompt benchmark\n\n"
        "Each mode is a fresh engine; one warm request publishes the shared prompt blocks, then "
        "`num_requests` new requests with the same shared prefix and distinct suffixes are timed. "
        "`prefix_hits`/`prefix_tokens_reused` come from scheduler stats; `effective_prefill_tokens` "
        "is the prompt work expected after prefix reuse. Raw data are in `raw.csv`.\n"
    )
    if directory:
        print(f"wrote {directory}")
    return 0 if parity else 1


if __name__ == "__main__":
    raise SystemExit(main())
