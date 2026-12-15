"""Batch 1/2/4/8: uncached full-prefix recomputation vs cached engine.

This fills the missing batched no-cache baseline noted in the v1 roadmap.  Both
paths use identical weights, prompts and greedy decoding; the uncached path
right-pads the current contexts and recomputes every token each step, while the
cached path uses the continuous-batching engine and a paged KV cache.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    BenchmarkSuite,
    apply_dtype_arg,
    common_parser,
    configs_from_yaml,
    dtype_label,
    memory_snapshot,
    suite_name,
)
from mini_llm_infra.config import CacheConfig, SchedulerConfig  # noqa: E402
from mini_llm_infra.engine import InferenceEngine  # noqa: E402
from mini_llm_infra.generation import generate_greedy_batch_no_cache  # noqa: E402
from mini_llm_infra.model.transformer import CausalLMModel  # noqa: E402
from mini_llm_infra.request import GenerateRequest, SamplingParams  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("Batch KV-cache matrix: uncached batched prefix vs cached engine")
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--output-len", type=int, default=8)
    parser.add_argument("--attention-backend", default="eager")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    model_config, _, _, raw = configs_from_yaml(args.config or DEFAULT_CONFIG)
    dtype = apply_dtype_arg(torch.float32 if device.type != "cuda" else torch.float16, args.dtype)
    model = CausalLMModel(model_config, attention_backend=args.attention_backend, device=device, dtype=dtype)
    batch_sizes = [int(value) for value in args.batch_sizes.split(",")]
    vocab = model_config.vocab_size
    prompts_by_batch = {
        batch: [
            [(row * 31 + token * 7 + args.seed) % vocab for token in range(args.prompt_len)]
            for row in range(batch)
        ]
        for batch in batch_sizes
    }
    config = {
        "experiment": "batch_kv",
        "model": model_config.to_dict(),
        "batch_sizes": batch_sizes,
        "prompt_len": args.prompt_len,
        "output_len": args.output_len,
        "dtype": dtype_label(dtype),
        "device": str(device),
        "attention_backend": args.attention_backend,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "seed": args.seed,
    }
    suite = BenchmarkSuite(
        name=suite_name("batch_kv", args),
        config=config,
        device=str(device),
        out_root=args.out_root,
        model_name=raw.get("name", "tiny"),
        dtype=dtype_label(dtype),
        persist=not args.no_write,
    )
    config_name = raw.get("name", "tiny")
    print(
        f"device={device} dtype={dtype} config={config_name} "
        f"prompt={args.prompt_len} output={args.output_len}"
    )

    def run_nocache(prompts):
        started = time.perf_counter()
        result = generate_greedy_batch_no_cache(model, prompts, args.output_len)
        return result, (time.perf_counter() - started) * 1e3

    def make_engine(batch: int):
        tokens = args.prompt_len + args.output_len + 4
        cache_config = CacheConfig(
            block_size=16,
            num_blocks=max(8, (batch * tokens + 15) // 16 + 4),
            dtype=dtype,
            backend="paged",
            device=str(device),
        )
        scheduler_config = SchedulerConfig(
            max_num_seqs=batch,
            max_num_batched_tokens=max(2048, args.prompt_len * batch + args.output_len * batch),
        )
        engine = InferenceEngine.from_config(
            model_config,
            cache_config,
            scheduler_config,
            model=model,
            attention_backend=args.attention_backend,
            max_stalled_steps=64,
        )
        return engine

    def run_cached(engine, prompts):
        requests = [
            GenerateRequest(prompt=prompt, sampling_params=SamplingParams(max_new_tokens=args.output_len))
            for prompt in prompts
        ]
        started = time.perf_counter()
        outputs = engine.generate(requests)
        wall_ms = (time.perf_counter() - started) * 1e3
        return outputs, wall_ms

    def record(batch, backend, wall_ms, tokens, extra):
        suite.record(
            phase="batch_kv",
            backend=backend,
            label=f"batch{batch}-{backend}",
            batch_size=batch,
            prompt_len=args.prompt_len,
            output_len=args.output_len,
            latency_ms=wall_ms,
            tokens_per_sec=tokens / (wall_ms / 1e3) if wall_ms else None,
            peak_memory_bytes=memory_snapshot(str(device)),
            **extra,
        )

    for batch in batch_sizes:
        prompts = prompts_by_batch[batch]
        for _ in range(max(0, args.warmup)):
            run_nocache(prompts)
            engine = make_engine(batch)
            run_cached(engine, prompts)

        for repeat_idx in range(args.repeat):
            result, wall_ms = run_nocache(prompts)
            record(
                batch,
                "none",
                wall_ms,
                sum(len(output) for output in result.token_ids),
                {
                    "repeat_idx": repeat_idx,
                    "forward_tokens": result.num_forward_tokens,
                    "steps": result.steps,
                },
            )
            print(
                f"batch={batch:>2} none    wall={wall_ms:>9.1f}ms "
                f"tokens={sum(len(o) for o in result.token_ids)}"
            )

            engine = make_engine(batch)
            outputs, wall_ms = run_cached(engine, prompts)
            record(
                batch,
                "cached",
                wall_ms,
                sum(len(output.output_token_ids) for output in outputs),
                {
                    "repeat_idx": repeat_idx,
                    "forward_tokens": None,
                    "steps": engine.stats.steps,
                    "prefill_steps": engine.stats.prefill_steps,
                    "decode_steps": engine.stats.decode_steps,
                    "kv_bytes": engine.cache.memory_bytes(),
                },
            )
            print(
                f"batch={batch:>2} cached  wall={wall_ms:>9.1f}ms "
                f"tokens={sum(len(o.output_token_ids) for o in outputs)}"
            )

    directory = suite.finalize(
        "# Batch KV-cache matrix\n\n"
        "Uncached batched full-prefix recomputation (`none`) vs paged cached continuous "
        "batching (`cached`) at batch 1/2/4/8.  Token counts are in `forward_tokens` "
        "for the uncached path so the recomputation can be checked.\n"
    )
    if directory:
        print(f"wrote {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
