#!/usr/bin/env python
"""Profile attention prefill/decode with the PyTorch profiler.

Produces a Chrome trace (viewable in `chrome://tracing` or `perfetto`) plus a
printed table of the slowest kernel-level ops. Traces are written outside git
(`.cache/traces/` by default) because they are large.

    uv run python scripts/profile_attention.py --device cpu --seq-len 512
    uv run python scripts/profile_attention.py --device cuda --seq-len 2048 --backend sdpa

On CUDA, `--export-nsys` additionally records that Nsight Systems is the follow-up
tool for system-level analysis (nsys itself is not invoked from here).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mini_llm_infra.kernels import build_attention_backend  # noqa: E402
from mini_llm_infra.model.metadata import AttentionMetadata  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402


def _inputs(*, heads: int, kv_heads: int, head_dim: int, q_len: int, kv_len: int, dtype, device):
    q = torch.randn(1, heads, q_len, head_dim, dtype=dtype, device=device)
    k = torch.randn(1, kv_heads, kv_len, head_dim, dtype=dtype, device=device)
    v = torch.randn(1, kv_heads, kv_len, head_dim, dtype=dtype, device=device)
    metadata = AttentionMetadata(
        phase="prefill" if q_len > 1 else "decode",
        q_lens=torch.tensor([q_len], dtype=torch.long, device=device),
        kv_lens=torch.tensor([kv_len], dtype=torch.long, device=device),
        slot_mapping=torch.zeros(q_len, dtype=torch.long, device=device),
        token_indices=torch.arange(q_len, dtype=torch.long, device=device),
    )
    return q, k, v, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", default="eager", help="eager | sdpa | triton")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--kv-heads", type=int, default=2)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--export-nsys", action="store_true")
    args = parser.parse_args(argv)

    device = resolve_device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    try:
        backend = build_attention_backend(args.backend)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    scale = args.head_dim**-0.5
    prefill = _inputs(
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        q_len=args.seq_len,
        kv_len=args.seq_len,
        dtype=dtype,
        device=device,
    )
    decode = _inputs(
        heads=args.heads,
        kv_heads=args.kv_heads,
        head_dim=args.head_dim,
        q_len=1,
        kv_len=args.seq_len,
        dtype=dtype,
        device=device,
    )

    for _ in range(3):  # warmup outside the profile window
        for q, k, v, metadata in (prefill, decode):
            backend.forward(q, k, v, metadata=metadata, scale=scale)

    output = args.out or Path(".cache/traces") / f"attention-{args.backend}-{device.type}-{args.seq_len}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(
        activities=activities,
        record_shapes=True,
        on_trace_ready=torch.profiler.tensorboard_trace_handler(str(output.parent)),
    ) as profiler:
        for _ in range(args.steps):
            for q, k, v, metadata in (prefill, decode):
                backend.forward(q, k, v, metadata=metadata, scale=scale)

    table = profiler.key_averages().table(sort_by="self_cpu_time_total", row_limit=12)
    print(table)
    print(f"\ntrace handler wrote into {output.parent}")

    if args.export_nsys:
        print(
            "For system-level analysis on the CUDA host:\n"
            f"  nsys profile --trace=cuda,nvtx -o .cache/traces/attention-nsys \\\n"
            f"    python scripts/profile_attention.py --device cuda --backend {args.backend} "
            f"--seq-len {args.seq_len}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
