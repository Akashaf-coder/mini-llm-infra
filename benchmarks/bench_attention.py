"""Week-5 benchmark: eager vs SDPA, prefill vs decode, shape sensitivity.

This measures **kernels only** (no model, no scheduler), because that is the only
way to separate kernel cost from batch-assembly cost.  For every (backend, phase,
seq_len, head configuration) it reports wall time, effective TFLOP/s, peak memory
and -- for SDPA -- which sub-kernel the dispatcher actually used.

The point of the exercise is that there is no universal winner: decode is
memory-bandwidth-bound (reading the KV cache), prefill is compute-bound
(O(seq^2)), and SDPA's advantage depends on which fused kernel it picks.
"""

from __future__ import annotations

import torch

from common import (  # noqa: E402
    BenchmarkSuite,
    apply_dtype_arg,
    common_parser,
    dtype_label,
    measure_single,
    memory_snapshot,
    suite_name,
)
from mini_llm_infra.kernels import build_attention_backend  # noqa: E402
from mini_llm_infra.kernels.sdpa_attention import active_sdpa_backend  # noqa: E402
from mini_llm_infra.model.metadata import AttentionMetadata  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402
from mini_llm_infra.utils.stats import summarize  # noqa: E402

SHAPES = [
    {"label": "mha-h4-d64", "heads": 4, "kv_heads": 4, "head_dim": 64},
    {"label": "gqa-h8-kv2-d64", "heads": 8, "kv_heads": 2, "head_dim": 64},
    {"label": "gqa-h8-kv1-d128", "heads": 8, "kv_heads": 1, "head_dim": 128},
]


def _qkv(*, batch: int, heads: int, kv_heads: int, head_dim: int, q_len: int, kv_len: int, dtype, device):
    q = torch.randn(batch, heads, q_len, head_dim, dtype=dtype, device=device)
    k = torch.randn(batch, kv_heads, kv_len, head_dim, dtype=dtype, device=device)
    v = torch.randn(batch, kv_heads, kv_len, head_dim, dtype=dtype, device=device)
    metadata = AttentionMetadata(
        phase="prefill" if q_len > 1 else "decode",
        q_lens=torch.full((batch,), q_len, dtype=torch.long, device=device),
        kv_lens=torch.full((batch,), kv_len, dtype=torch.long, device=device),
        slot_mapping=torch.zeros(batch * q_len, dtype=torch.long, device=device),
        token_indices=torch.arange(batch * q_len, dtype=torch.long, device=device),
    )
    return q, k, v, metadata


def _flops(*, batch: int, heads: int, q_len: int, kv_len: int, head_dim: int) -> float:
    """QK^T and PV matmul FLOPs (multiply-add counted as 2)."""
    return 2 * 2 * batch * heads * q_len * kv_len * head_dim


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("Attention backends: eager vs sdpa vs triton")
    parser.add_argument("--seq-lens", default=None, help="comma separated")
    parser.add_argument("--backends", default="eager,sdpa")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    dtype = apply_dtype_arg(torch.float32 if device.type != "cuda" else torch.float16, args.dtype)
    seq_lens = (
        tuple(int(value) for value in args.seq_lens.split(","))
        if args.seq_lens
        else ((128, 512) if args.quick else (128, 512, 1024))
    )
    backends = [name.strip() for name in args.backends.split(",") if name.strip()]
    if "cuda" in str(device) and "triton" not in backends:
        backends.append("triton")  # decode-only; prefill falls back and is counted

    config = {
        "experiment": "attention",
        "device": str(device),
        "dtype": dtype_label(dtype),
        "backends": backends,
        "seq_lens": list(seq_lens),
        "shapes": SHAPES,
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "sdpa_dispatch": active_sdpa_backend(device, dtype),
        "seed": args.seed,
    }
    suite = BenchmarkSuite(
        name=suite_name("attention", args),
        config=config,
        device=str(device),
        out_root=args.out_root,
        model_name="kernel-only",
        dtype=dtype_label(dtype),
        persist=not args.no_write,
    )
    print(f"device={device} dtype={dtype} sdpa={config['sdpa_dispatch']}")

    instantiated: dict[str, object] = {}
    for name in backends:
        try:
            instantiated[name] = build_attention_backend(name)
        except RuntimeError as exc:
            print(f"skip backend {name}: {exc}")

    print(f"{'shape':<18}{'phase':<9}{'seq':>6}{'backend':<8}{'p50 ms':>9}{'TFLOP/s':>9}{'mem MB':>8}")
    for shape in SHAPES:
        for phase in ("prefill", "decode"):
            for seq_len in seq_lens:
                q_len = seq_len if phase == "prefill" else 1
                kv_len = seq_len
                q, k, v, metadata = _qkv(
                    batch=args.batch_size,
                    heads=shape["heads"],
                    kv_heads=shape["kv_heads"],
                    head_dim=shape["head_dim"],
                    q_len=q_len,
                    kv_len=kv_len,
                    dtype=dtype,
                    device=device,
                )
                scale = shape["head_dim"] ** -0.5
                flops = _flops(
                    batch=args.batch_size,
                    heads=shape["heads"],
                    q_len=q_len,
                    kv_len=kv_len,
                    head_dim=shape["head_dim"],
                )
                for name, backend in instantiated.items():

                    def fn(backend=backend, q=q, k=k, v=v, metadata=metadata, scale=scale):
                        return backend.forward(q, k, v, metadata=metadata, scale=scale)

                    try:
                        latencies = measure_single(
                            fn, device=str(device), warmup=args.warmup, repeat=args.repeat
                        )
                    except (RuntimeError, torch.OutOfMemoryError) as exc:
                        suite.record_failure(
                            str(exc),
                            phase=phase,
                            backend=name,
                            prompt_len=seq_len,
                            output_len=kv_len,
                            label=shape["label"],
                            batch_size=args.batch_size,
                            attention_shape=shape["label"],
                            head_dim=shape["head_dim"],
                            num_heads=shape["heads"],
                            num_kv_heads=shape["kv_heads"],
                        )
                        continue
                    stats = summarize(latencies)
                    tflops = flops / (stats["p50"] / 1e3) / 1e12 if stats["p50"] > 0 else None
                    suite.record(
                        phase=phase,
                        backend=name,
                        label=shape["label"],
                        attention_shape=shape["label"],
                        head_dim=shape["head_dim"],
                        num_heads=shape["heads"],
                        num_kv_heads=shape["kv_heads"],
                        prompt_len=seq_len,
                        output_len=kv_len,
                        batch_size=args.batch_size,
                        latency_ms=stats["p50"],
                        latency_min_ms=stats["min"],
                        latency_p95_ms=stats["p95"],
                        flops=flops,
                        tflops=tflops,
                        peak_memory_bytes=memory_snapshot(str(device)),
                        is_cached=False,
                        repeat_idx=0,
                    )
                    print(
                        f"{shape['label']:<18}{phase:<9}{seq_len:>6}{name:<8}"
                        f"{stats['p50']:>9.3f}{(tflops or 0):>9.2f}"
                        f"{(memory_snapshot(str(device)) or 0) / 1e6:>8.1f}"
                    )

    notes = f"""# Attention backends: eager vs SDPA

## Question
For which shapes does PyTorch SDPA beat the naive eager implementation, and does
the answer differ between prefill and decode?

## Method
Kernel-only measurement with random tensors, batch {args.batch_size},
dtype {dtype_label(dtype)}, device `{device}`. Warmup {args.warmup}, repeat
{args.repeat}; median reported. FLOPs = 2 * 2 * B * H * q_len * kv_len * head_dim.
SDPA dispatch info: {config["sdpa_dispatch"]}.

## Limitations
- Kernel-only: no scheduler, no KV gather, no sampling.
- CPU/MPS results reflect those backends' matmul libraries; they are not CUDA results.
- `eager` materialises the full score matrix, so memory scales as q_len * kv_len;
  large prefill shapes are expected to be memory-bound rather than compute-bound.
- The Triton decode kernel only covers decode; prefill falls back to eager and the
  fallback count is recorded, never silently ignored.

## Conclusion
Read summary.csv per (shape, phase). Do not generalise one shape's winner: decode is
bandwidth-bound and prefill is compute-bound, so the ranking is expected to differ.
"""
    directory = suite.finalize(notes)
    if directory:
        print(f"\nwrote {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
