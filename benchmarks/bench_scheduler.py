"""Week-4 benchmark: Serial vs Static vs Continuous batching.

The three modes share one scheduler implementation, so the only variable is the
admission policy.  For each (workload, mode, concurrency) the driver submits
requests at their arrival offsets, runs the engine to completion, and reports:

* throughput (output tokens/s, requests/s);
* TTFT, TPOT, E2E and queue-wait percentiles (P50/P95/P99);
* fairness (coefficient of variation of E2E) -- a scheduling win that only moves
  the tail is not a win;
* scheduler overhead as a fraction of step time, and padding waste.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

from common import (  # noqa: E402
    BenchmarkSuite,
    apply_dtype_arg,
    common_parser,
    configs_from_yaml,
    dtype_label,
    suite_name,
    warmup_device,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mini_llm_infra.cache import (
    build_kv_cache,  # noqa: E402
)
from mini_llm_infra.config import CacheConfig, SchedulerConfig  # noqa: E402
from mini_llm_infra.engine import InferenceEngine  # noqa: E402
from mini_llm_infra.model.transformer import CausalLMModel  # noqa: E402
from mini_llm_infra.request import SamplingParams  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402
from mini_llm_infra.utils.stats import summarize  # noqa: E402
from workloads import (  # noqa: E402
    Workload,
    poisson_workload,
    scheduling_matrix,
    staggered_workload,
)

BLOCK_SIZE = 16


def drive(engine: InferenceEngine, workload: Workload) -> list:
    """Submit requests at their arrival offsets and step until all finish."""
    submitted = 0
    results: list = []
    started = engine.clock()
    while submitted < len(workload.requests) or engine.has_unfinished_requests():
        now_ms = (engine.clock() - started) * 1e3
        while submitted < len(workload.requests) and workload.requests[submitted].arrival_ms <= now_ms:
            request = workload.requests[submitted]
            engine.add_request(
                request.prompt_token_ids,
                SamplingParams(max_new_tokens=request.max_new_tokens),
                request_id=f"{workload.name}-{submitted}",
            )
            submitted += 1
        if engine.has_unfinished_requests():
            results.extend(engine.step())
            continue
        if submitted < len(workload.requests):
            next_arrival = workload.requests[submitted].arrival_ms / 1e3
            finished = engine.clock() - started
            time.sleep(max(0.0, min(next_arrival - finished, 0.005)))
    return results


def _percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    stats = summarize(values)
    return {
        "p50": stats["p50"],
        "p95": stats["p95"],
        "p99": stats["p99"],
        "mean": stats["mean"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("Scheduler: serial vs static vs continuous batching")
    parser.add_argument("--modes", default="serial,static,continuous")
    parser.add_argument("--concurrency", default=None, help="comma separated, e.g. 1,4,8")
    parser.add_argument("--attention-backend", default="eager")
    parser.add_argument("--workloads", default=None, help="comma separated subset of workload names")
    parser.add_argument(
        "--arrival",
        default="simultaneous",
        choices=["simultaneous", "interval", "poisson"],
        help="arrival pattern; 'simultaneous' keeps every request at t=0",
    )
    parser.add_argument("--interval-ms", type=float, default=100.0)
    parser.add_argument("--poisson-mean-ms", type=float, default=100.0)
    parser.add_argument("--chunked-prefill", action="store_true", help="split long prompts across steps")
    parser.add_argument(
        "--enable-preemption", action="store_true", help="recompute victim requests instead of stalling"
    )
    parser.add_argument("--token-budget", type=int, default=None, help="override max_num_batched_tokens")
    parser.add_argument(
        "--kv-capacity-factor", type=float, default=1.0, help="shrink KV pool to trigger preemption"
    )
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    model_config, _, _, raw = configs_from_yaml(
        args.config or (Path(__file__).parents[1] / "configs" / "tiny.yaml")
    )
    dtype = apply_dtype_arg(
        __import__("torch").float32 if device.type != "cuda" else __import__("torch").float16,
        args.dtype,
    )
    model = CausalLMModel(model_config, attention_backend=args.attention_backend, device=device, dtype=dtype)

    modes = [mode.strip() for mode in args.modes.split(",") if mode.strip()]
    concurrency_levels = (
        tuple(int(value) for value in args.concurrency.split(","))
        if args.concurrency
        else ((1, 4) if args.quick else (1, 2, 4, 8))
    )
    workloads = scheduling_matrix(seed=args.seed, vocab_size=model_config.vocab_size)
    if args.workloads:
        wanted = {name.strip() for name in args.workloads.split(",")}
        workloads = [workload for workload in workloads if workload.name in wanted]
    if args.quick:
        workloads = workloads[:2]
    if args.arrival == "interval":
        workloads = [staggered_workload(workload, args.interval_ms) for workload in workloads]
    elif args.arrival == "poisson":
        workloads = [
            poisson_workload(workload, args.poisson_mean_ms, seed=args.seed + index)
            for index, workload in enumerate(workloads)
        ]

    config = {
        "experiment": "scheduler",
        "model": model_config.to_dict(),
        "dtype": dtype_label(dtype),
        "modes": modes,
        "concurrency": list(concurrency_levels),
        "workloads": [workload.describe() for workload in workloads],
        "arrival": args.arrival,
        "interval_ms": args.interval_ms,
        "poisson_mean_ms": args.poisson_mean_ms,
        "block_size": BLOCK_SIZE,
        "attention_backend": args.attention_backend,
        "chunked_prefill": args.chunked_prefill,
        "enable_preemption": args.enable_preemption,
        "token_budget": args.token_budget,
        "kv_capacity_factor": args.kv_capacity_factor,
        "seed": args.seed,
        "device": str(device),
    }
    suite = BenchmarkSuite(
        name=suite_name("scheduler", args),
        config=config,
        device=str(device),
        out_root=args.out_root,
        model_name=raw.get("name", "tiny"),
        dtype=dtype_label(dtype),
        persist=not args.no_write,
    )

    warmup_device(str(device))
    print(f"device={device} dtype={dtype} workloads={[w.name for w in workloads]}")
    header = (
        f"{'workload':<20}{'mode':<12}{'conc':>5}{'wall ms':>10}{'req/s':>8}{'tok/s':>9}"
        f"{'ttft p50':>10}{'tpot p50':>10}{'e2e p95':>10}{'fair cv':>9}{'sched%':>8}"
    )
    print(header)

    for workload in workloads:
        max_prompt = max(request.prompt_len for request in workload.requests)
        max_output = max(request.max_new_tokens for request in workload.requests)
        for mode in modes:
            for concurrency in concurrency_levels:
                if concurrency > len(workload.requests):
                    continue
                # Long-output workloads are expensive; probe both ends only.
                if max_output >= 256 and concurrency not in (1, concurrency_levels[-1]):
                    continue
                capacity = max(4, int(concurrency * (max_prompt + max_output) * args.kv_capacity_factor))
                cache_config = CacheConfig(
                    block_size=BLOCK_SIZE,
                    num_blocks=max(4, -(-capacity // BLOCK_SIZE)),
                    dtype=dtype,
                    backend="paged",
                    device=str(device),
                )
                scheduler_config = SchedulerConfig(
                    max_num_seqs=concurrency,
                    max_num_batched_tokens=args.token_budget
                    or max(256, 2 * max_prompt * max(1, concurrency // 2)),
                    chunked_prefill=args.chunked_prefill,
                    enable_preemption=args.enable_preemption,
                )
                engine = InferenceEngine(
                    model,
                    build_kv_cache(cache_config, model_config),
                    cache_config,
                    scheduler_config,
                    batching_mode=mode,  # type: ignore[arg-type]
                )
                wall_started = engine.clock()
                outputs = drive(engine, workload)
                wall_ms = (engine.clock() - wall_started) * 1e3

                ttfts = [out.metrics.ttft_ms for out in outputs if out.metrics.ttft_ms is not None]
                tpots = [out.metrics.tpot_ms for out in outputs if out.metrics.tpot_ms is not None]
                e2es = [out.metrics.e2e_ms for out in outputs if out.metrics.e2e_ms is not None]
                waits = [
                    out.metrics.queue_wait_ms for out in outputs if out.metrics.queue_wait_ms is not None
                ]
                output_tokens = sum(len(out.output_token_ids) for out in outputs)
                total_tokens = sum(
                    out.metrics.num_prompt_tokens + len(out.output_token_ids) for out in outputs
                )
                step_ms = engine.stats.prefill_ms + engine.stats.decode_ms + engine.stats.sampling_ms
                scheduler_fraction = (
                    engine.stats.scheduler_ms / (engine.stats.scheduler_ms + step_ms)
                    if (engine.stats.scheduler_ms + step_ms) > 0
                    else 0.0
                )
                summary = {
                    "latency_ms": wall_ms,
                    "tokens_per_sec": output_tokens / (wall_ms / 1e3) if wall_ms > 0 else None,
                    "ttft_ms": np.median(ttfts) if ttfts else None,
                    "tpot_ms": np.median(tpots) if tpots else None,
                    "peak_memory_bytes": None,
                }
                for out in outputs:
                    suite.record(
                        phase="request",
                        label=f"{workload.name}-{mode}-c{concurrency}",
                        concurrency=concurrency,
                        mode=mode,
                        batch_size=concurrency,
                        block_size=BLOCK_SIZE,
                        prompt_len=out.metrics.num_prompt_tokens,
                        output_len=out.metrics.num_output_tokens,
                        ttft_ms=out.metrics.ttft_ms,
                        tpot_ms=out.metrics.tpot_ms,
                        latency_ms=out.metrics.e2e_ms,
                        queue_wait_ms=out.metrics.queue_wait_ms,
                        prefill_ms=out.metrics.prefill_ms,
                        decode_steps=out.metrics.decode_steps,
                    )
                suite.record(
                    phase="aggregate",
                    label=f"{workload.name}-{mode}-c{concurrency}",
                    concurrency=concurrency,
                    mode=mode,
                    batch_size=concurrency,
                    block_size=BLOCK_SIZE,
                    prompt_len=int(np.mean([r.prompt_len for r in workload.requests])),
                    output_len=int(np.mean([r.max_new_tokens for r in workload.requests])),
                    latency_ms=wall_ms,
                    tokens_per_sec=summary["tokens_per_sec"],
                    ttft_ms=summary["ttft_ms"],
                    tpot_ms=summary["tpot_ms"],
                    output_tokens_per_sec=output_tokens / (wall_ms / 1e3) if wall_ms else None,
                    total_tokens_per_sec=total_tokens / (wall_ms / 1e3) if wall_ms else None,
                    requests_per_sec=len(outputs) / (wall_ms / 1e3) if wall_ms else None,
                    ttft_p50=_percentiles(ttfts).get("p50"),
                    ttft_p95=_percentiles(ttfts).get("p95"),
                    ttft_p99=_percentiles(ttfts).get("p99"),
                    tpot_p50=_percentiles(tpots).get("p50"),
                    tpot_p95=_percentiles(tpots).get("p95"),
                    e2e_p50=_percentiles(e2es).get("p50"),
                    e2e_p95=_percentiles(e2es).get("p95"),
                    e2e_p99=_percentiles(e2es).get("p99"),
                    queue_wait_p95=_percentiles(waits).get("p95"),
                    fairness_cv=(float(np.std(e2es) / np.mean(e2es)) if e2es and np.mean(e2es) > 0 else None),
                    scheduler_overhead_fraction=scheduler_fraction,
                    padding_waste_tokens=engine.stats.padding_waste_tokens,
                    steps=engine.stats.steps,
                    preemptions=engine.scheduler.stats.get("preemptions", 0),
                    starved_steps=engine.scheduler.stats.get("starved_steps", 0),
                    admission_blocked_budget=engine.scheduler.stats.get("admission_blocked_budget", 0),
                    admission_blocked_blocks=engine.scheduler.stats.get("admission_blocked_blocks", 0),
                )
                print(
                    f"{workload.name:<20}{mode:<12}{concurrency:>5}{wall_ms:>10.1f}"
                    f"{len(outputs) / (wall_ms / 1e3):>8.2f}{summary['tokens_per_sec'] or 0:>9.1f}"
                    f"{summary['ttft_ms'] or 0:>10.1f}{summary['tpot_ms'] or 0:>10.2f}"
                    f"{_percentiles(e2es).get('p95') or 0:>10.1f}"
                    f"{float(np.std(e2es) / np.mean(e2es)) if e2es and np.mean(e2es) > 0 else 0:>9.2f}"
                    f"{scheduler_fraction * 100:>8.1f}"
                )

    notes = f"""# Scheduling: serial vs static vs continuous batching

## Question
How do throughput, TTFT, TPOT, tail latency and fairness change when the same
requests run serially, as one static batch, or under continuous batching?

## Method
One tiny random-weight model ({raw.get("name", "tiny")}), greedy decoding, dtype
{dtype_label(dtype)}, device `{device}`. Workloads: {[w.name for w in workloads]}.
Requests are submitted at their arrival offsets; modes differ only in admission
policy (same scheduler code). Concurrency levels: {list(concurrency_levels)}.

## Limitations
- Static batching is measured with *right-padded* batches, so its prefill cost is
  inflated by padding; that is part of the effect being measured, and
  `padding_waste_tokens` makes it explicit.
- On a tiny model, per-step Python overhead dominates; absolute throughput is not
  representative of a GPU serving stack.
- Left-padding (HF convention) is not used, so results differ from an HF static
  batch baseline by the padding layout.
- No preemption, no chunked prefill: a long prompt can delay admission of short ones.

## Conclusion
See summary.csv. Expect static batching to win throughput when all requests have
the same shape, and continuous batching to win whenever arrival times and lengths
are mixed -- quantified by `e2e_p95`, `fairness_cv` and `ttft_p50`.
"""
    directory = suite.finalize(notes)
    if directory:
        print(f"\nwrote {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
