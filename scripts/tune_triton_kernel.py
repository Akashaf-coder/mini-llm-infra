#!/usr/bin/env python
"""Sweep launch configurations for the Triton decode kernel.

The kernel has three knobs — ``BLOCK_N`` (KV tokens per program iteration),
``num_warps`` and ``num_stages`` — and the right values depend on the GPU, the head
dimension and the batch size. This script measures instead of guessing:

* for every configuration it first verifies numerics against the eager reference
  (the 4-ulp budget from `docs/decisions/0005-fp16-tolerance.md`), so a fast-but-wrong
  configuration is recorded as an error rather than as a winner;
* it then times the kernel with CUDA events (warmup + repeats, median) and reports the
  achieved KV bandwidth, because decode attention is bandwidth-bound: bytes read are
  ``2 * batch * kv_heads * kv_len * head_dim * itemsize``;
* every row is written to ``results/<date>/triton_tuning/`` with the full config.

Usage (CUDA host only; on a CPU-only machine it prints the plan and exits):

    uv run python scripts/tune_triton_kernel.py --dry-run
    uv run python scripts/tune_triton_kernel.py --seq-lens 128,1024,4096 --repeat 50
    uv run python scripts/tune_triton_kernel.py --block-n 32,64,128,256 --warps 1,2,4,8
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from mini_llm_infra.kernels import build_attention_backend  # noqa: E402
from mini_llm_infra.kernels.triton_attention import HAS_TRITON  # noqa: E402
from mini_llm_infra.model.metadata import AttentionMetadata  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.timing import measure_cuda_events  # noqa: E402

FP16_ULP_BUDGET = 4.0
DEFAULT_BLOCK_NS = (32, 64, 128, 256)
DEFAULT_WARP_COUNTS = (1, 2, 4, 8)
DEFAULT_STAGE_COUNTS = (2,)


def kv_bytes(*, batch: int, kv_heads: int, kv_len: int, head_dim: int, itemsize: int) -> int:
    """Bytes of K and V read by one decode attention call."""
    return 2 * batch * kv_heads * kv_len * head_dim * itemsize


def build_inputs(
    *,
    batch: int,
    heads: int,
    kv_heads: int,
    head_dim: int,
    kv_len: int,
    dtype: torch.dtype,
    device: str,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, AttentionMetadata]:
    generator = torch.Generator(device=device).manual_seed(seed)
    q = torch.randn(batch, heads, 1, head_dim, generator=generator, device=device, dtype=dtype)
    k = torch.randn(batch, kv_heads, kv_len, head_dim, generator=generator, device=device, dtype=dtype)
    v = torch.randn(batch, kv_heads, kv_len, head_dim, generator=generator, device=device, dtype=dtype)
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(batch, dtype=torch.long, device=device),
        kv_lens=torch.full((batch,), kv_len, dtype=torch.long, device=device),
        slot_mapping=torch.zeros(batch, dtype=torch.long, device=device),
        token_indices=torch.arange(batch, dtype=torch.long, device=device),
    )
    return q, k, v, metadata


def ulp_gap(actual: torch.Tensor, expected: torch.Tensor, dtype: torch.dtype) -> float:
    """Max absolute difference expressed in units of the dtype's epsilon."""
    eps = torch.finfo(dtype).eps
    return float((actual.float() - expected.float()).abs().max()) / eps


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=14)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--seq-lens", default="128,1024,4096")
    parser.add_argument("--block-n", default=None, help="comma separated BLOCK_N values")
    parser.add_argument("--warps", default=None, help="comma separated num_warps values")
    parser.add_argument("--stages", default=None, help="comma separated num_stages values")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--out-root", default="results")
    parser.add_argument("--dry-run", action="store_true", help="print the plan, touch nothing")
    args = parser.parse_args(argv)

    seq_lens = [int(value) for value in args.seq_lens.split(",")]
    block_ns = [int(value) for value in args.block_n.split(",")] if args.block_n else list(DEFAULT_BLOCK_NS)
    warps = [int(value) for value in args.warps.split(",")] if args.warps else list(DEFAULT_WARP_COUNTS)
    stages = [int(value) for value in args.stages.split(",")] if args.stages else list(DEFAULT_STAGE_COUNTS)
    dtype = torch.float16 if args.dtype == "float16" else torch.bfloat16

    combos = [(block_n, warp, stage) for block_n in block_ns for warp in warps for stage in stages]
    print(
        f"plan: {len(combos)} launch configs x {len(seq_lens)} seq lens | "
        f"batch={args.batch} heads={args.heads}/{args.kv_heads} head_dim={args.head_dim} "
        f"dtype={args.dtype}"
    )
    print(f"      BLOCK_N={block_ns} warps={warps} stages={stages} warmup={args.warmup} repeat={args.repeat}")

    if args.dry_run:
        print("\ndry run: no CUDA work performed")
        return 0
    if not HAS_TRITON:
        print("skip: Triton is not installed on this host", file=sys.stderr)
        return 0
    device = resolve_device(args.device)
    if device.type != "cuda":
        print(f"skip: {device} is not a CUDA device", file=sys.stderr)
        return 0

    from common import BenchmarkSuite, yamlable  # noqa: PLC0415

    config = {
        "experiment": "triton_tuning",
        "kernel": "decode_online_softmax",
        "batch": args.batch,
        "heads": args.heads,
        "kv_heads": args.kv_heads,
        "head_dim": args.head_dim,
        "dtype": args.dtype,
        "seq_lens": seq_lens,
        "block_ns": block_ns,
        "warps": warps,
        "stages": stages,
        "warmup": args.warmup,
        "repeat": args.repeat,
    }
    suite = BenchmarkSuite(
        name="triton_tuning",
        config=yamlable(config),
        device=str(device),
        out_root=args.out_root,
        model_name="kernel-only",
        dtype=args.dtype,
    )
    itemsize = torch.tensor([], dtype=dtype).element_size()
    eager = build_attention_backend("eager")
    print(f"\n{'seq':>6}{'block_n':>8}{'warps':>6}{'stages':>7}{'p50 ms':>9}{'GB/s':>8}{'ulp':>6}{'ok':>4}")

    for seq_len in seq_lens:
        q, k, v, metadata = build_inputs(
            batch=args.batch,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            kv_len=seq_len,
            dtype=dtype,
            device=str(device),
        )
        reference = eager.forward(q, k, v, metadata=metadata, scale=args.head_dim**-0.5)
        traffic = kv_bytes(
            batch=args.batch,
            kv_heads=args.kv_heads,
            kv_len=seq_len,
            head_dim=args.head_dim,
            itemsize=itemsize,
        )
        for block_n, warp, stage in combos:
            from mini_llm_infra.kernels.triton_attention import TritonAttentionBackend

            backend = TritonAttentionBackend(block_n=block_n, num_warps=warp, num_stages=stage)
            label = f"seq{seq_len}-bn{block_n}-w{warp}-s{stage}"
            try:
                out = backend.forward(q, k, v, metadata=metadata, scale=args.head_dim**-0.5)
                gap = ulp_gap(out, reference, dtype)
                latencies = measure_cuda_events(
                    lambda backend=backend, q=q, k=k, v=v, metadata=metadata: backend.forward(
                        q, k, v, metadata=metadata, scale=args.head_dim**-0.5
                    ),
                    warmup=args.warmup,
                    iters=args.repeat,
                    device=device,
                )
            except Exception as exc:  # noqa: BLE001 - a rejected config is a result
                suite.record_failure(
                    str(exc),
                    phase="decode",
                    backend="triton",
                    prompt_len=seq_len,
                    label=label,
                    block_size=block_n,
                    num_warps=warp,
                    num_stages=stage,
                )
                print(f"{seq_len:>6}{block_n:>8}{warp:>6}{stage:>7}   rejected: {str(exc)[:40]}")
                continue

            median = float(torch.tensor(latencies).median())
            bandwidth = traffic / (median / 1e3) / 1e9
            ok = gap <= FP16_ULP_BUDGET
            suite.record(
                phase="decode",
                backend="triton",
                prompt_len=seq_len,
                output_len=1,
                label=label,
                block_size=block_n,
                num_warps=warp,
                num_stages=stage,
                latency_ms=median,
                latency_p95_ms=float(torch.tensor(latencies).quantile(0.95)),
                tokens_per_sec=1.0 / (median / 1e3),
                kv_bytes_read=traffic,
                bandwidth_gbps=bandwidth,
                ulp_gap=gap,
                status="ok" if ok else "numerics",
            )
            print(
                f"{seq_len:>6}{block_n:>8}{warp:>6}{stage:>7}{median:>9.4f}"
                f"{bandwidth:>8.0f}{gap:>6.1f}{'yes' if ok else 'NO':>4}"
            )

    notes = """# Triton decode kernel: launch-configuration sweep

## Question
Which `BLOCK_N` / `num_warps` / `num_stages` is best for the decode kernel on this GPU,
and how close does it get to the memory bandwidth the KV traffic implies?

## Method
Kernel-only, no model. Each configuration is first checked against the eager reference
(4-ulp fp16 budget, `docs/decisions/0005-fp16-tolerance.md`), then timed with CUDA events
after warmup; median of the repeats is reported. Achieved bandwidth =
`2 * batch * kv_heads * kv_len * head_dim * itemsize / latency`.

## Limitations
- One GPU, one dtype, one head configuration per run; the winner does not transfer
  without re-measuring.
- `GB/s` is a lower bound on real traffic: it ignores the extra reads for `repeat_kv`.
- Configurations that Triton rejects are recorded as rows with `status=error`, not dropped.

## Conclusion
See `summary.csv`; pick the best `block_size`/`num_warps` per sequence length rather than
one global setting, and re-run this script whenever the GPU or the shape changes.
"""
    directory = suite.finalize(notes)
    if directory:
        print(f"\nwrote {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
