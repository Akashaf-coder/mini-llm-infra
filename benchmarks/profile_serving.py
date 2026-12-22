"""Profile Qwen2/tiny serving: engine accounting, torch.profiler and per-module CUDA events.

This is the P0.5 diagnostic, not a benchmark replacement.  It answers where the
remaining per-step time goes instead of guessing:

1. **Engine accounting** over one full workload: scheduler / prefill / decode /
   sampling from ``engine.stats`` and the unaccounted remainder (input building,
   output building, Python glue).
2. **torch.profiler** over a few decode steps after an unprofiled prefill: top CPU
   and CUDA ops, Python functions (via ``with_stack``), plus a Chrome trace.
3. **Component events** (CUDA): forward hooks around each layer, attention/MLP and
   its projections record start/end CUDA events; aggregated totals and means are
   saved as CSV.  This pass is skipped for CUDA-graph replay (the Python hooks do
   not run inside a graph).

The model is constructed with the requested attention backend *before* the engine
is created; this is the contract that serving benchmarks now enforce too.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bench_serving import (  # noqa: E402
    build_hf_model,
    run_hf,
    run_ours,
    warm_engine,
    warm_hf,
)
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
from mini_llm_infra.model.adapters.qwen2 import Qwen2Adapter, load_checkpoint  # noqa: E402
from mini_llm_infra.model.transformer import CausalLMModel  # noqa: E402
from mini_llm_infra.request import SamplingParams  # noqa: E402
from mini_llm_infra.utils.device import resolve_device, synchronize  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402
from workloads import fixed_workload, mixed_workload  # noqa: E402


def _percentile(values: list[float], q: float) -> float | None:
    return float(np.percentile(values, q)) if values else None


def _enqueue(engine: InferenceEngine, workload) -> None:
    for index, request in enumerate(workload.requests):
        engine.add_request(
            request.prompt_token_ids,
            SamplingParams(max_new_tokens=request.max_new_tokens),
            request_id=f"profile-{index}",
        )


def _truncated_workload(workload, max_new_tokens: int):
    """Same prompts, shortened outputs (used only for the HF profile trace)."""
    requests = [
        replace(request, max_new_tokens=min(request.max_new_tokens, max_new_tokens))
        for request in workload.requests
    ]
    return type(workload)(name=f"{workload.name}-profile", requests=requests, seed=workload.seed)


def _build_ours(args, device, dtype):
    if args.hf_path:
        model, adapter, tokenizer = load_checkpoint(
            args.hf_path,
            device=str(device),
            dtype=dtype,
            attention_backend=args.attention_backend,
            fused_add_rmsnorm=args.fused_add_rmsnorm,
        )
        model_config = model.config
        model_name = Path(args.hf_path).name
    else:
        model_config, _, _, raw = configs_from_yaml(args.config)
        if args.fused_add_rmsnorm:
            model_config = model_config.replace(fused_add_rmsnorm=True)
        model = CausalLMModel(
            model_config,
            attention_backend=args.attention_backend,
            device=device,
            dtype=dtype,
        )
        tokenizer = None
        model_name = raw.get("name", "tiny")
    if model.attention_backend_name != args.attention_backend:
        raise RuntimeError(
            f"requested {args.attention_backend!r} but model is {model.attention_backend_name!r}"
        )
    model.eval()
    tokens = args.prompt_len + args.output_len
    cache_config = CacheConfig(
        block_size=16,
        num_blocks=max(8, (args.max_num_seqs * (tokens + 4) + 15) // 16 + 4),
        dtype=dtype,
        backend="paged",
        device=str(device),
    )
    budget = max(2048, args.prompt_len * args.max_num_seqs)
    scheduler_config = SchedulerConfig(
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=budget,
    )
    engine = InferenceEngine.from_config(
        model_config,
        cache_config,
        scheduler_config,
        model=model,
        tokenizer=tokenizer,
        attention_backend=args.attention_backend,
        use_cuda_graph=args.cuda_graph,
    )
    return engine, model, model_config, model_name, tokenizer


def _profile_activities(device):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    return activities


def _top_rows(prof, top: int) -> list[dict]:
    rows = []
    for event in prof.key_averages():
        rows.append(
            {
                "key": event.key,
                "count": event.count,
                "cpu_self_ms": event.self_cpu_time_total / 1e3,
                "cpu_total_ms": event.cpu_time_total / 1e3,
                "cuda_self_ms": getattr(event, "self_cuda_time_total", 0) / 1e3,
                "cuda_total_ms": getattr(event, "cuda_time_total", 0) / 1e3,
            }
        )
    rows.sort(key=lambda row: max(row["cpu_self_ms"], row["cuda_self_ms"]), reverse=True)
    return rows[:top]


def _python_function_rows(prof, top: int) -> list[dict]:
    grouped: dict[str, dict] = {}
    for event in prof.events():
        if not getattr(event, "is_python_function", False):
            continue
        row = grouped.setdefault(
            event.name,
            {"function": event.name, "count": 0, "cpu_total_ms": 0.0, "cpu_self_ms": 0.0},
        )
        row["count"] += 1
        row["cpu_total_ms"] += event.cpu_time_total / 1e3
        row["cpu_self_ms"] += event.self_cpu_time_total / 1e3
    return sorted(grouped.values(), key=lambda row: row["cpu_total_ms"], reverse=True)[:top]


class _ComponentEvents:
    """Forward hooks with CUDA events around per-layer modules."""

    def __init__(self, model: CausalLMModel, device) -> None:
        self.model = model
        self.device = device
        self.records: list[tuple[str, float, float]] = []
        self._handles = []
        self._pending_events: list = []
        self._starts: dict[str, list[tuple[float, torch.cuda.Event | None]]] = defaultdict(list)

    def _pairs(self):
        yield self.model.embed_tokens, "embed"
        for index, layer in enumerate(self.model.layers):
            prefix = f"layer.{index}"
            yield layer, prefix
            yield layer.self_attn, f"{prefix}.self_attn"
            yield layer.self_attn.q_proj, f"{prefix}.q_proj"
            yield layer.self_attn.k_proj, f"{prefix}.k_proj"
            yield layer.self_attn.v_proj, f"{prefix}.v_proj"
            yield layer.self_attn.o_proj, f"{prefix}.o_proj"
            yield layer.mlp, f"{prefix}.mlp"
            yield layer.mlp.gate_proj, f"{prefix}.gate_proj"
            yield layer.mlp.up_proj, f"{prefix}.up_proj"
            yield layer.mlp.down_proj, f"{prefix}.down_proj"
            yield layer.input_layernorm, f"{prefix}.input_layernorm"
            yield layer.post_attention_layernorm, f"{prefix}.post_attention_layernorm"
        yield self.model.norm, "final_norm"
        yield self.model.lm_head, "lm_head"

    def attach(self) -> None:
        for module, label in self._pairs():

            def pre_hook(_module, _args, _label=label):
                event = None
                if self.device.type == "cuda":
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                self._starts[_label].append((time.perf_counter(), event))

            def post_hook(_module, _args, _output, _label=label):
                started, start_event = self._starts[_label].pop()
                cpu_ms = (time.perf_counter() - started) * 1e3
                if start_event is not None:
                    end_event = torch.cuda.Event(enable_timing=True)
                    end_event.record()
                    # Elapsed time is computed only after synchronize; CUDA events
                    # are asynchronous and cannot be read during the pass.
                    self._pending_events.append((_label, cpu_ms, start_event, end_event))
                else:
                    self.records.append((_label, cpu_ms, 0.0))

            self._handles.append(module.register_forward_pre_hook(pre_hook))
            self._handles.append(module.register_forward_hook(post_hook))

    def begin(self) -> None:
        self.records = []
        self._pending_events = []
        self._starts.clear()
        self.attach()

    def detach(self) -> list[dict]:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        if self.device.type == "cuda" and self._pending_events:
            synchronize(self.device)
            for label, cpu_ms, start_event, end_event in self._pending_events:
                self.records.append((label, cpu_ms, start_event.elapsed_time(end_event)))
        grouped: dict[str, dict] = {}
        for label, cpu_ms, gpu_ms in self.records:
            row = grouped.setdefault(
                label,
                {"label": label, "calls": 0, "cpu_ms_total": 0.0, "gpu_ms_total": 0.0},
            )
            row["calls"] += 1
            row["cpu_ms_total"] += cpu_ms
            row["gpu_ms_total"] += gpu_ms
        rows = list(grouped.values())
        for row in rows:
            row["cpu_ms_mean"] = row["cpu_ms_total"] / row["calls"]
            row["gpu_ms_mean"] = row["gpu_ms_total"] / row["calls"] if row["gpu_ms_total"] else 0.0
        return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("Profile serving: engine accounting, torch.profiler, module CUDA events")
    parser.add_argument("--hf-path", default=None)
    parser.add_argument("--num-requests", type=int, default=8)
    parser.add_argument("--prompt-len", type=int, default=256)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--max-num-seqs", type=int, default=8)
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--fused-add-rmsnorm", action="store_true")
    parser.add_argument("--workload", choices=["fixed", "mixed"], default="fixed")
    parser.add_argument("--impls", default="ours,hf", help="comma separated ours,hf")
    parser.add_argument("--decode-steps", type=int, default=4)
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--no-layer-events", action="store_true")
    parser.add_argument("--no-graph-timing", action="store_true")
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--profile-no-write", action="store_true")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    dtype = apply_dtype_arg(torch.float32 if device.type != "cuda" else torch.float16, args.dtype)
    args.attention_backend = args.attention_backend or ("sdpa" if device.type == "cuda" else "eager")
    impls = {item.strip() for item in args.impls.split(",") if item.strip()}
    if not impls or not impls <= {"ours", "hf"}:
        raise SystemExit("--impls must contain ours and/or hf")

    if args.hf_path:
        model, adapter, tokenizer = load_checkpoint(
            args.hf_path,
            device=str(device),
            dtype=dtype,
            attention_backend=args.attention_backend,
        )
        model_config = model.config
        model_name = Path(args.hf_path).name
        hf_state = None
    else:
        model_config, _, _, raw = configs_from_yaml(args.config)
        if args.fused_add_rmsnorm:
            model_config = model_config.replace(fused_add_rmsnorm=True)
        model = CausalLMModel(
            model_config, attention_backend=args.attention_backend, device=device, dtype=dtype
        )
        tokenizer = None
        model_name = raw.get("name", "tiny")
        adapter = Qwen2Adapter()
        hf_state = adapter.to_hf_state_dict(model)
    model.eval()
    vocab = model_config.vocab_size
    if args.workload == "fixed":
        workload = fixed_workload(
            num_requests=args.num_requests,
            prompt_len=args.prompt_len,
            output_len=args.output_len,
            vocab_size=vocab,
            seed=args.seed,
        )
    else:
        workload = mixed_workload(
            num_requests=args.num_requests,
            short=(32, 64),
            long=(256, min(512, model_config.max_position_embeddings - 64)),
            output_len=args.output_len,
            vocab_size=vocab,
            seed=args.seed + 1,
        )

    config = {
        "experiment": "profile_serving",
        "model": model_config.to_dict(),
        "model_name": model_name,
        "dtype": dtype_label(dtype),
        "device": str(device),
        "attention_backend": args.attention_backend,
        "fused_add_rmsnorm": args.fused_add_rmsnorm,
        "cuda_graph": args.cuda_graph,
        "workload": args.workload,
        "num_requests": len(workload.requests),
        "prompt_len": args.prompt_len,
        "output_len": args.output_len,
        "max_num_seqs": args.max_num_seqs,
        "decode_steps": args.decode_steps,
        "seed": args.seed,
    }
    persist = not (args.no_write or args.profile_no_write)
    suite = BenchmarkSuite(
        name=suite_name("profile_serving", args),
        config=config,
        device=str(device),
        out_root=args.out_root,
        model_name=model_name,
        dtype=dtype_label(dtype),
        persist=persist,
    )
    directory = suite.directory
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)

    def make_engine():
        tokens = args.prompt_len + args.output_len
        cache_config = CacheConfig(
            block_size=16,
            num_blocks=max(8, (args.max_num_seqs * (tokens + 4) + 15) // 16 + 4),
            dtype=dtype,
            backend="paged",
            device=str(device),
        )
        scheduler_config = SchedulerConfig(
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=max(2048, args.prompt_len * args.max_num_seqs),
        )
        return InferenceEngine.from_config(
            model_config,
            cache_config,
            scheduler_config,
            model=model,
            tokenizer=tokenizer,
            attention_backend=args.attention_backend,
            use_cuda_graph=args.cuda_graph,
        )

    if "ours" in impls:
        engine = make_engine()
        # 1) un-instrumented accounting over the full workload
        warm_engine(
            engine, batch=len(workload.requests), seq_len=max(r.prompt_len for r in workload.requests)
        )
        started = time.perf_counter()
        outputs = run_ours(engine, workload, tokenizer)
        wall_ms = (time.perf_counter() - started) * 1e3
        stats = engine.stats
        accounted = stats.scheduler_ms + stats.prefill_ms + stats.decode_ms + stats.sampling_ms
        unaccounted = wall_ms - accounted
        tokens = sum(len(out.output_token_ids) for out in outputs)
        suite.record(
            phase="engine_accounting",
            backend=args.attention_backend,
            label=f"{workload.name}-ours-engine-accounting",
            batch_size=len(workload.requests),
            latency_ms=wall_ms,
            tokens_per_sec=tokens / (wall_ms / 1e3) if wall_ms else None,
            steps=stats.steps,
            prefill_steps=stats.prefill_steps,
            decode_steps=stats.decode_steps,
            scheduler_ms=stats.scheduler_ms,
            prefill_ms=stats.prefill_ms,
            decode_ms=stats.decode_ms,
            sampling_ms=stats.sampling_ms,
            unaccounted_ms=unaccounted,
            accounted_fraction=accounted / wall_ms if wall_ms else None,
            input_tokens=sum(r.prompt_len for r in workload.requests),
        )
        print(
            f"[ours] wall={wall_ms:.1f}ms steps={stats.steps} scheduler={stats.scheduler_ms:.1f} "
            f"prefill={stats.prefill_ms:.1f} decode={stats.decode_ms:.1f} "
            f"sampling={stats.sampling_ms:.1f} unaccounted={unaccounted:.1f} "
            f"tokens/s={tokens / (wall_ms / 1e3):.1f}"
        )

        # 2) torch.profiler over a few decode steps (prefill outside the capture)
        engine.reset()
        _enqueue(engine, workload)
        engine.step()  # prefill + first token; not profiled
        activities = _profile_activities(device)
        prof = torch.profiler.profile(
            activities=activities,
            record_shapes=False,
            profile_memory=False,
            with_stack=True,
        )
        with prof:
            for _ in range(max(1, args.decode_steps)):
                engine.step()
        synchronize(device)
        top_rows = _top_rows(prof, args.top)
        function_rows = _python_function_rows(prof, args.top)
        if directory is not None:
            _write_csv(directory / "profile_top.csv", top_rows)
            _write_csv(directory / "profile_functions.csv", function_rows)
            if not args.no_trace:
                prof.export_chrome_trace(str(directory / "ours_trace.json"))
        print("  top CPU/CUDA ops (self ms):")
        for row in top_rows[:8]:
            print(
                f"    {row['key'][:60]:<60} cpu={row['cpu_self_ms']:.2f} "
                f"cuda={row['cuda_self_ms']:.2f} n={row['count']}"
            )
        print("  top Python/model functions (inclusive ms):")
        for row in function_rows[:6]:
            print(f"    {row['function'][:70]:<70} {row['cpu_total_ms']:.1f} n={row['count']}")

        # 3) per-module CUDA event breakdown on decode steps
        if not args.no_layer_events and not args.cuda_graph:
            engine.reset()
            _enqueue(engine, workload)
            engine.step()  # prefill outside the component measurement
            timer = _ComponentEvents(model, device)
            timer.begin()
            for _ in range(max(1, args.decode_steps)):
                engine.step()
            component_rows = timer.detach()
            component_rows.sort(key=lambda row: row["gpu_ms_total"] or row["cpu_ms_total"], reverse=True)
            if directory is not None:
                _write_csv(directory / "components.csv", component_rows)
            print("  top modules (total ms across decode profile steps):")
            for row in component_rows[:10]:
                print(
                    f"    {row['label']:<34} calls={row['calls']} "
                    f"cpu={row['cpu_ms_total']:.2f} gpu={row['gpu_ms_total']:.2f}"
                )
        elif args.cuda_graph:
            print("  component events skipped: CUDA graph replay does not run Python hooks")

        # 4) graph timing split: CUDA event around replay vs sampler wall (wait)
        if args.cuda_graph and device.type == "cuda" and not args.no_graph_timing:
            engine.reset()
            _enqueue(engine, workload)
            engine.step()  # prefill outside the graph timing pass
            graph_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            sampling_wall: list[float] = []
            original_decode = engine.runner.decode
            original_sample = engine.sampler.sample

            def timed_decode(batch):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                result = original_decode(batch)
                end.record()
                graph_events.append((start, end))
                return result

            def timed_sample(*args, **kwargs):
                started = time.perf_counter()
                result = original_sample(*args, **kwargs)
                sampling_wall.append((time.perf_counter() - started) * 1e3)
                return result

            engine.runner.decode = timed_decode
            engine.sampler.sample = timed_sample
            for _ in range(max(1, args.decode_steps)):
                engine.step()
            synchronize(device)
            engine.runner.decode = original_decode
            engine.sampler.sample = original_sample
            graph_ms = [start.elapsed_time(end) for start, end in graph_events]
            timing_rows = [
                {
                    "step": index,
                    "graph_gpu_ms": graph_ms[index],
                    "sampling_wall_ms": sampling_wall[index],
                    "sampling_excess_ms": sampling_wall[index] - graph_ms[index],
                }
                for index in range(min(len(graph_ms), len(sampling_wall)))
            ]
            if directory is not None:
                _write_csv(directory / "graph_timing.csv", timing_rows)
            if timing_rows:
                suite.record(
                    phase="graph_timing",
                    backend=args.attention_backend,
                    label=f"{workload.name}-ours-graph-timing",
                    batch_size=len(workload.requests),
                    latency_ms=sum(graph_ms) / len(graph_ms),
                    decode_steps=len(graph_ms),
                    graph_gpu_ms=sum(graph_ms) / len(graph_ms),
                    sampling_wall_ms=sum(sampling_wall) / len(sampling_wall),
                    sampling_excess_ms=(sum(sampling_wall) - sum(graph_ms)) / len(sampling_wall),
                )
                print(
                    f"  graph timing: graph_gpu={sum(graph_ms) / len(graph_ms):.3f} ms/step "
                    f"sampling_wall={sum(sampling_wall) / len(sampling_wall):.3f} ms "
                    f"sampling_excess={((sum(sampling_wall) - sum(graph_ms)) / len(sampling_wall)):.3f} ms"
                )

    if "hf" in impls:
        hf_model = build_hf_model(
            model_config,
            adapter,
            str(device),
            dtype,
            weights=hf_state,
            hf_path=args.hf_path,
        )
        warm_hf(
            hf_model,
            batch=len(workload.requests),
            seq_len=max(r.prompt_len for r in workload.requests),
            device=str(device),
        )
        short_workload = _truncated_workload(workload, max(1, args.decode_steps + 1))
        prof = torch.profiler.profile(
            activities=_profile_activities(device),
            record_shapes=False,
            profile_memory=False,
            with_stack=True,
        )
        with prof:
            result = run_hf(hf_model, short_workload, device=str(device))
        synchronize(device)
        top_rows = _top_rows(prof, args.top)
        function_rows = _python_function_rows(prof, args.top)
        if directory is not None:
            _write_csv(directory / "hf_profile_top.csv", top_rows)
            _write_csv(directory / "hf_profile_functions.csv", function_rows)
            if not args.no_trace:
                prof.export_chrome_trace(str(directory / "hf_trace.json"))
        suite.record(
            phase="engine_accounting",
            backend="hf-transformers",
            label=f"{workload.name}-hf",
            batch_size=len(workload.requests),
            latency_ms=result["total_ms"],
            tokens_per_sec=result["throughput"],
            notes="HF profile uses a shortened output (decode_steps+1) for the trace",
        )
        print(f"[hf] profiled total={result['total_ms']:.1f}ms throughput={result['throughput']:.1f}")
        for row in top_rows[:8]:
            print(
                f"    {row['key'][:60]:<60} cpu={row['cpu_self_ms']:.2f} "
                f"cuda={row['cuda_self_ms']:.2f} n={row['count']}"
            )

    if directory is not None:
        (directory / "config.json").write_text(json.dumps(config, indent=2))
        suite.finalize(
            "# Serving profiling\n\n"
            "Engine accounting separates scheduler/prefill/decode/sampling from unaccounted Python\n"
            "glue. `profile_top.csv`/`profile_functions.csv` are torch.profiler views over decode\n"
            "steps; `components.csv` is a separate CUDA-event-instrumented decode pass (nested\n"
            "components overlap and must not be summed blindly). See the script docstring for\n"
            "method and limitations; this is diagnostic, not a benchmark replacement.\n"
        )
        print(f"wrote {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
