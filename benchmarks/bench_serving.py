"""Week-8 serving benchmark: this engine vs the Hugging Face static-batch baseline.

Both paths run the *same weights* on the same device and decode greedily, so the
comparison isolates the serving mechanism (continuous batching + paged KV) rather
than the model:

* ``mini-llm-infra``: ``InferenceEngine`` with continuous batching and a paged cache;
* ``hf-transformers``: ``generate``-style greedy loop with the HF KV cache and a
  left-padded static batch (the standard HF serving pattern).

Reports throughput (output tokens/s, requests/s) and TTFT/TPOT/E2E percentiles.
HF cannot report per-request TTFT for a static batch, so its TTFT is the prefill
of the whole batch -- stated explicitly instead of being hidden.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common import (  # noqa: E402
    BenchmarkSuite,
    apply_dtype_arg,
    common_parser,
    configs_from_yaml,
    dtype_label,
    suite_name,
    warmup_device,
)
from mini_llm_infra.config import CacheConfig, SchedulerConfig  # noqa: E402
from mini_llm_infra.engine import InferenceEngine  # noqa: E402
from mini_llm_infra.model.adapters.qwen2 import Qwen2Adapter, load_checkpoint  # noqa: E402
from mini_llm_infra.model.transformer import CausalLMModel  # noqa: E402
from mini_llm_infra.request import GenerateRequest, SamplingParams  # noqa: E402
from mini_llm_infra.utils.device import resolve_device, synchronize  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402
from workloads import fixed_workload, mixed_workload  # noqa: E402


def build_hf_model(
    model_config,
    adapter: Qwen2Adapter,
    device: str,
    dtype,
    *,
    weights=None,
    hf_path: str | None = None,
):
    """Build the HF baseline with *identical* weights to the engine model.

    Two routes exist because the two model sources differ:

    * ``--hf-path``: engine weights came from the checkpoint, so load the HF model
      from the same directory — identity by construction, no state-dict round trip.
    * tiny random config: HF has no checkpoint, so build the architecture from
      ``Qwen2Config`` and load the engine's state dict (converted by the adapter).
    """
    from transformers import AutoModelForCausalLM, Qwen2Config  # noqa: PLC0415

    if hf_path is not None:
        return (
            AutoModelForCausalLM.from_pretrained(hf_path, dtype=dtype, attn_implementation="eager")
            .to(device=device)
            .eval()
        )

    if weights is None:
        raise ValueError("build_hf_model needs either hf_path or weights")

    hf_config = Qwen2Config(
        vocab_size=model_config.vocab_size,
        hidden_size=model_config.hidden_size,
        intermediate_size=model_config.intermediate_size,
        num_hidden_layers=model_config.num_layers,
        num_attention_heads=model_config.num_attention_heads,
        num_key_value_heads=model_config.num_kv_heads,
        max_position_embeddings=model_config.max_position_embeddings,
        rms_norm_eps=model_config.rms_norm_eps,
        rope_theta=model_config.rope_theta,
        tie_word_embeddings=model_config.tie_word_embeddings,
        hidden_act=model_config.hidden_act,
    )
    model = AutoModelForCausalLM.from_config(hf_config, attn_implementation="eager")
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"HF baseline load mismatch: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}"
        )
    return model.to(device=device, dtype=dtype).eval()


def run_ours(engine: InferenceEngine, workload, tokenizer=None) -> list:
    engine.reset()
    return engine.generate(
        [
            GenerateRequest(
                prompt=request.prompt_token_ids,
                sampling_params=SamplingParams(max_new_tokens=request.max_new_tokens),
                request_id=f"req-{index}",
            )
            for index, request in enumerate(workload.requests)
        ]
    )


def warm_engine(engine: InferenceEngine, *, batch: int, seq_len: int) -> None:
    """Exercise the real prefill+decode path once so module loading is not measured.

    A plain matmul warmup is not enough: the first SDPA call at a given shape triggers
    cuDNN/cuBLAS workspace setup, which cost 1.5 s on the first measured request of the
    GPU run -- all of it landing inside TTFT.
    """
    engine.reset()
    engine.generate(
        [
            GenerateRequest(
                prompt=[(index % 1000) + 1] * seq_len,
                sampling_params=SamplingParams(max_new_tokens=2),
                request_id=f"warm-{index}",
            )
            for index in range(max(1, min(batch, 8)))
        ]
    )
    engine.reset()


@torch.inference_mode()
def warm_hf(hf_model, *, batch: int, seq_len: int, device: str) -> None:
    """One prefill + one decode at the workload's shape, then discard the result."""
    batch = max(1, min(batch, 8))
    ids = torch.randint(1, 1000, (batch, seq_len), device=device)
    out = hf_model(input_ids=ids, use_cache=True)
    tokens = out.logits[:, -1].argmax(dim=-1, keepdim=True)
    hf_model(input_ids=tokens, past_key_values=out.past_key_values, use_cache=True)
    synchronize(device)


@torch.inference_mode()
def run_hf(hf_model, workload, *, device: str, pad_token_id: int = 0) -> dict[str, float]:
    """Greedy static-batch generation with the HF KV cache."""
    prompts = [request.prompt_token_ids for request in workload.requests]
    max_new = max(request.max_new_tokens for request in workload.requests)
    max_len = max(len(prompt) for prompt in prompts)
    batch = len(prompts)

    ids = torch.full((batch, max_len), pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros((batch, max_len), dtype=torch.long, device=device)
    for row, prompt in enumerate(prompts):
        ids[row, max_len - len(prompt) :] = torch.tensor(prompt, dtype=torch.long, device=device)
        mask[row, max_len - len(prompt) :] = 1

    synchronize(device)
    import time

    started = time.perf_counter()
    outputs = hf_model(input_ids=ids, attention_mask=mask, use_cache=True)
    prefill_ms = (time.perf_counter() - started) * 1e3

    logits = outputs.logits[:, -1]
    past = outputs.past_key_values
    generated: list[list[int]] = [[] for _ in range(batch)]
    finished = [False] * batch
    step_times: list[float] = []
    input_ids = torch.argmax(logits, dim=-1, keepdim=True)

    for _ in range(max_new):
        if all(finished):
            break
        step_started = time.perf_counter()
        outputs = hf_model(input_ids=input_ids, attention_mask=None, past_key_values=past, use_cache=True)
        step_times.append((time.perf_counter() - step_started) * 1e3)
        past = outputs.past_key_values
        tokens = torch.argmax(outputs.logits[:, -1], dim=-1)
        for row in range(batch):
            if not finished[row]:
                generated[row].append(int(tokens[row].item()))
                if len(generated[row]) >= workload.requests[row].max_new_tokens:
                    finished[row] = True
        input_ids = tokens.unsqueeze(-1)

    total_ms = (time.perf_counter() - started) * 1e3
    total_tokens = sum(len(tokens) for tokens in generated)
    return {
        "prefill_ms": prefill_ms,
        "total_ms": total_ms,
        "total_tokens": float(total_tokens),
        "throughput": total_tokens / (total_ms / 1e3) if total_ms > 0 else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("Serving: mini-llm-infra vs Hugging Face baseline")
    parser.add_argument("--hf-path", default=None, help="local HF checkpoint dir (real weights)")
    parser.add_argument("--num-requests", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=128)
    parser.add_argument("--output-len", type=int, default=32)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
        help="engine token budget; defaults to max(2048, longest_prompt * max_num_seqs) "
        "so the whole batch can be prefilled in one step, as the HF baseline does",
    )
    parser.add_argument("--skip-hf", action="store_true")
    parser.add_argument(
        "--fused-add-rmsnorm",
        action="store_true",
        help="experimental CUDA add+post_attention_RMSNorm kernel (off by default)",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="opt-in static CUDA graph for triton_paged decode (CUDA only)",
    )
    parser.add_argument(
        "--serving-repeat",
        type=int,
        default=1,
        help="repeat each full serving workload this many times; summary rows add P50/P95/P99",
    )
    parser.add_argument(
        "--attention-backend",
        default=None,
        help="engine attention backend; defaults to sdpa on CUDA and eager otherwise, "
        "to match the fused kernels the HF baseline uses",
    )
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    dtype = apply_dtype_arg(torch.float32 if device.type != "cuda" else torch.float16, args.dtype)
    adapter = Qwen2Adapter()

    # Match the fused kernels the HF baseline uses; comparing our eager path against
    # HF's SDPA would confound two variables.  This must be chosen before the model
    # is constructed: InferenceEngine.from_config does not replace an already-built
    # model, so passing attention_backend later would be silently ignored.
    attention_backend = args.attention_backend or ("sdpa" if device.type == "cuda" else "eager")

    if args.hf_path:
        model, adapter, tokenizer = load_checkpoint(
            args.hf_path,
            device=str(device),
            dtype=dtype,
            attention_backend=attention_backend,
            fused_add_rmsnorm=args.fused_add_rmsnorm,
        )
        model_config = model.config
        model_name = Path(args.hf_path).name
        hf_state = None
    else:
        model_config, _, _, raw = configs_from_yaml(
            args.config or (Path(__file__).parents[1] / "configs" / "tiny.yaml")
        )
        if args.fused_add_rmsnorm:
            model_config = model_config.replace(fused_add_rmsnorm=True)
        model = CausalLMModel(model_config, attention_backend=attention_backend, device=device, dtype=dtype)
        tokenizer = None
        model_name = raw.get("name", "tiny")
        hf_state = adapter.to_hf_state_dict(model)

    if model.attention_backend_name != attention_backend:
        raise RuntimeError(
            f"benchmark requested attention backend {attention_backend!r} but built "
            f"{model.attention_backend_name!r}"
        )
    model.eval()
    warmup_device(str(device))

    workloads = [
        fixed_workload(
            num_requests=args.num_requests,
            prompt_len=args.prompt_len,
            output_len=args.output_len,
            vocab_size=model_config.vocab_size,
            seed=args.seed,
        ),
        mixed_workload(
            num_requests=args.num_requests,
            short=(32, 64),
            long=(256, min(512, model_config.max_position_embeddings - 64)),
            output_len=args.output_len,
            vocab_size=model_config.vocab_size,
            seed=args.seed + 1,
        ),
    ]
    if args.quick:
        workloads = workloads[:1]

    # Size the pool and the token budget from the actual traces, not from --prompt-len:
    # the mixed workload deliberately contains much longer prompts.
    longest_prompt = max(max(request.prompt_len for request in workload.requests) for workload in workloads)
    longest_output = max(
        max(request.max_new_tokens for request in workload.requests) for workload in workloads
    )
    cache_config = CacheConfig(
        block_size=16,
        num_blocks=max(
            8,
            -(-(args.max_num_seqs * (longest_prompt + longest_output)) // 16) + 4,
        ),
        dtype=dtype,
        backend="paged",
        device=str(device),
    )
    # A budget of `longest_prompt + 1` lets exactly one prompt in per step, which
    # serialises prefill while the HF baseline prefills the whole batch at once -- that
    # is a configuration artefact, not a property of continuous batching.
    budget = args.max_num_batched_tokens or max(2048, longest_prompt * args.max_num_seqs)
    scheduler_config = SchedulerConfig(
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=budget,
    )

    config = {
        "experiment": "serving",
        "model": model_config.to_dict(),
        "model_name": model_name,
        "dtype": dtype_label(dtype),
        "device": str(device),
        "num_requests": args.num_requests,
        "prompt_len": args.prompt_len,
        "output_len": args.output_len,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": budget,
        "block_size": 16,
        "hf_path": args.hf_path,
        "attention_backend": attention_backend,
        "fused_add_rmsnorm": args.fused_add_rmsnorm,
        "cuda_graph": args.cuda_graph,
        "serving_repeat": args.serving_repeat,
        "seed": args.seed,
    }
    suite = BenchmarkSuite(
        name=suite_name("serving", args),
        config=config,
        device=str(device),
        out_root=args.out_root,
        model_name=model_name,
        dtype=dtype_label(dtype),
        persist=not args.no_write,
    )

    print(f"device={device} dtype={dtype} model={model_name} attention={attention_backend}")
    print(f"{'workload':<10}{'impl':<18}{'req':>4}{'wall ms':>10}{'tok/s':>9}{'ttft ms':>9}{'e2e p95':>9}")

    hf_model = None
    if not args.skip_hf:
        try:
            hf_model = build_hf_model(
                model_config,
                adapter,
                str(device),
                dtype,
                weights=hf_state,
                hf_path=args.hf_path,
            )
        except Exception as exc:  # pragma: no cover - HF API drift
            print(f"  HF baseline unavailable: {exc}")
            suite.record_failure(str(exc), phase="serving", backend="hf-transformers", label="hf-build")

    repeat_rows: dict[tuple[str, str], list[dict]] = {}
    for repeat_idx in range(args.serving_repeat):
        for workload in workloads:
            longest_prompt = max(request.prompt_len for request in workload.requests)
            # Rebuild the engine per workload so neither side inherits a warm cache; the
            # device warmup above already paid the one-off CUDA/cuBLAS cost.
            engine = InferenceEngine.from_config(
                model_config,
                cache_config,
                scheduler_config,
                model=model,
                tokenizer=tokenizer,
                batching_mode="continuous",
                attention_backend=attention_backend,
                use_cuda_graph=args.cuda_graph,
            )
            warm_engine(engine, batch=len(workload.requests), seq_len=longest_prompt)
            if hf_model is not None:
                warm_hf(hf_model, batch=len(workload.requests), seq_len=longest_prompt, device=str(device))
            outputs = run_ours(engine, workload, tokenizer)
            wall_ms = max((out.metrics.e2e_ms or 0.0) for out in outputs)
            tokens = sum(len(out.output_token_ids) for out in outputs)
            ttfts = [out.metrics.ttft_ms for out in outputs if out.metrics.ttft_ms is not None]
            tpot_values = [out.metrics.tpot_ms for out in outputs if out.metrics.tpot_ms is not None]
            e2es = [out.metrics.e2e_ms for out in outputs if out.metrics.e2e_ms is not None]

            def pct(values: list[float], q: float) -> float | None:
                return float(np.percentile(values, q)) if values else None

            row = {
                "repeat_idx": repeat_idx,
                "latency_ms": wall_ms,
                "tokens_per_sec": tokens / (wall_ms / 1e3) if wall_ms else None,
                "ttft_ms": float(np.median(ttfts)) if ttfts else None,
                "tpot_ms": float(np.median(tpot_values)) if tpot_values else None,
                "ttft_p50_ms": pct(ttfts, 50),
                "ttft_p95_ms": pct(ttfts, 95),
                "ttft_p99_ms": pct(ttfts, 99),
                "tpot_p50_ms": pct(tpot_values, 50),
                "tpot_p95_ms": pct(tpot_values, 95),
                "tpot_p99_ms": pct(tpot_values, 99),
                "e2e_p95_ms": pct(e2es, 95),
                "e2e_p99_ms": pct(e2es, 99),
                "requests_per_sec": len(outputs) / (wall_ms / 1e3) if wall_ms else None,
            }
            repeat_rows.setdefault((workload.name, "mini-llm-infra"), []).append(row)
            suite.record(
                phase="serving",
                backend="mini-llm-infra",
                label=f"{workload.name}-ours",
                batch_size=workload.requests[0].prompt_len and len(workload.requests),
                concurrency=args.max_num_seqs,
                prompt_len=int(np.mean([r.prompt_len for r in workload.requests])),
                output_len=args.output_len,
                steps=engine.stats.steps,
                scheduler_overhead_fraction=engine.stats.scheduler_ms
                / max(1e-9, engine.stats.scheduler_ms + engine.stats.prefill_ms + engine.stats.decode_ms),
                num_requests=len(outputs),
                **row,
            )
            print(
                f"{workload.name:<10}{'mini-llm-infra':<18}{len(outputs):>4}{wall_ms:>10.1f}"
                f"{tokens / (wall_ms / 1e3):>9.1f}"
                f"{(np.median(ttfts) if ttfts else 0):>9.1f}{(np.percentile(e2es, 95) if e2es else 0):>9.1f}"
            )

            if hf_model is None:
                continue
            result = run_hf(hf_model, workload, device=str(device))
            hf_row = {
                "repeat_idx": repeat_idx,
                "latency_ms": result["total_ms"],
                "tokens_per_sec": result["throughput"],
                "ttft_ms": result["prefill_ms"],
                "requests_per_sec": len(workload.requests) / (result["total_ms"] / 1e3),
            }
            repeat_rows.setdefault((workload.name, "hf-transformers"), []).append(hf_row)
            suite.record(
                phase="serving",
                backend="hf-transformers",
                label=f"{workload.name}-hf",
                batch_size=len(workload.requests),
                concurrency=len(workload.requests),
                prompt_len=int(np.mean([r.prompt_len for r in workload.requests])),
                output_len=args.output_len,
                num_requests=len(workload.requests),
                **hf_row,
            )
            print(
                f"{workload.name:<10}{'hf-transformers':<18}{len(workload.requests):>4}"
                f"{result['total_ms']:>10.1f}{result['throughput']:>9.1f}"
                f"{result['prefill_ms']:>9.1f}{result['total_ms']:>9.1f}"
            )

    if args.serving_repeat > 1:
        for (workload_name, backend), rows in sorted(repeat_rows.items()):

            def summary(key: str, q: float, rows: list[dict] = rows) -> float | None:
                values = [float(row[key]) for row in rows if row.get(key) is not None]
                return float(np.percentile(values, q)) if values else None

            suite.record(
                phase="serving",
                backend=backend,
                label=f"{workload_name}-{backend}-summary",
                repeats=len(rows),
                latency_ms=summary("latency_ms", 50),
                tokens_per_sec=summary("tokens_per_sec", 50),
                ttft_ms=summary("ttft_ms", 50),
                tpot_ms=summary("tpot_ms", 50),
                ttft_p50_ms=summary("ttft_ms", 50),
                ttft_p95_ms=summary("ttft_ms", 95),
                ttft_p99_ms=summary("ttft_ms", 99),
                tpot_p50_ms=summary("tpot_ms", 50),
                tpot_p95_ms=summary("tpot_ms", 95),
                tpot_p99_ms=summary("tpot_ms", 99),
                latency_p95_ms=summary("latency_ms", 95),
                latency_p99_ms=summary("latency_ms", 99),
            )

    notes = f"""# Serving comparison: mini-llm-infra vs Hugging Face

## Question
With identical weights, dtype and device, how does continuous batching with a paged
KV cache compare with an HF static batch using the HF KV cache?

## Method
Model `{model_name}` ({model_config.num_layers} layers, {model_config.hidden_size}
hidden, GQA {model_config.num_attention_heads}/{model_config.num_kv_heads}),
dtype {dtype_label(dtype)}, device `{device}`. Greedy decoding. Workloads:
{[(w.name, len(w)) for w in workloads]}. HF uses a left-padded static batch and
`use_cache=True`.

## Limitations
- HF's TTFT is the prefill of the whole batch; per-request TTFT is not exposed by
  that API, so it is labelled as batch prefill rather than request TTFT.
- HF batching pads to the longest prompt; our engine pads per prefill batch too, so
  both waste work, but not necessarily equally (`padding_waste_tokens` in summary).
- No torch.compile, no quantization, no CUDA graphs on either side.
- With `--serving-repeat > 1`, per-repeat rows are retained and summary rows add
  P50/P95/P99 over the repeats; a single repeat is still the default for comparability
  with the earlier dataset.
- CPU/MPS numbers are dominated by host overhead for small models.

## Conclusion
Read summary.csv: compare `tokens_per_sec` and `ttft_ms` per workload. A smaller
engine is not automatically faster; what is claimed is the *mechanism*, measured.
"""
    directory = suite.finalize(notes)
    if directory:
        print(f"\nwrote {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
