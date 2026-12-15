"""Benchmark decode attention on a paged cache: gather vs fused block-table kernel.

This isolates the P0 question: when the KV cache is paged, does reading blocks
directly in the Triton kernel beat ``cache.read()`` (dense gather) followed by the
dense attention kernel?  It also measures the effect of the metadata/mask caches
indirectly by timing the same kernel path the engine uses.

It measures **one layer** per call; the per-step cost of a multi-layer model is
roughly ``num_layers x`` this number.  End-to-end serving is measured separately
by ``bench_serving.py --attention-backend ...``.

On a CPU-only host the Triton configurations are skipped; the script still prints
the plan with ``--dry-run``.
"""

from __future__ import annotations

import sys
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
from mini_llm_infra.cache.allocator import BlockAllocator  # noqa: E402
from mini_llm_infra.cache.block_table import BlockTable  # noqa: E402
from mini_llm_infra.cache.paged import PagedKVCache  # noqa: E402
from mini_llm_infra.config import CacheConfig  # noqa: E402
from mini_llm_infra.kernels import build_attention_backend  # noqa: E402
from mini_llm_infra.model.metadata import AttentionMetadata  # noqa: E402
from mini_llm_infra.utils.device import resolve_device  # noqa: E402
from mini_llm_infra.utils.seed import set_seed  # noqa: E402
from mini_llm_infra.utils.stats import summarize  # noqa: E402
from mini_llm_infra.utils.timing import measure_repeated  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "qwen2_0_5b.yaml"


def _make_cache_and_metadata(
    *,
    seq_len: int,
    batch: int,
    block_size: int,
    model_config,
    dtype: torch.dtype,
    device: torch.device,
    seed: int,
):
    blocks_per_req = (seq_len + block_size - 1) // block_size
    num_blocks = batch * blocks_per_req + 8
    cache = PagedKVCache(
        CacheConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            dtype=dtype,
            backend="paged",
            device=str(device),
        ),
        model_config.__class__(
            **{
                **model_config.to_dict(),
                "num_layers": 1,  # one layer is enough for a kernel benchmark
            }
        ),
    )
    allocator = BlockAllocator(num_blocks)
    generator = torch.Generator(device=device).manual_seed(seed)
    tables = []
    for row in range(batch):
        table = BlockTable(f"req-{row}", block_size, allocator)
        table.append_slots(seq_len)
        slots = table.slots_for(0, seq_len).to(device)
        keys = torch.randn(
            seq_len,
            cache.num_kv_heads,
            cache.head_dim,
            generator=generator,
            device=device,
            dtype=dtype,
        )
        values = torch.randn_like(keys)
        cache.write(0, keys, values, slots)
        tables.append(table)
    block_tables = torch.stack(
        [table.block_table_tensor(max(table.num_blocks for table in tables)) for table in tables]
    ).to(device)
    kv_lens = torch.full((batch,), seq_len, dtype=torch.long, device=device)
    metadata = AttentionMetadata(
        phase="decode",
        q_lens=torch.ones(batch, dtype=torch.long, device=device),
        kv_lens=kv_lens,
        slot_mapping=torch.zeros(batch, dtype=torch.long, device=device),
        token_indices=torch.arange(batch, dtype=torch.long, device=device),
        block_tables=block_tables,
        needs_token_select=False,
    )
    q = torch.randn(
        batch,
        model_config.num_attention_heads,
        1,
        model_config.head_dim,
        generator=generator,
        device=device,
        dtype=dtype,
    )
    return cache, metadata, q, kv_lens


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("Paged decode attention: gather vs fused Triton kernel")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument("--seq-lens", default="128,512,1024,2048")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--backends", default="sdpa,triton_paged")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = resolve_device(args.device)
    model_config, _, _, raw = configs_from_yaml(args.config or DEFAULT_CONFIG)
    dtype = apply_dtype_arg(torch.float16 if device.type == "cuda" else torch.float32, args.dtype)
    seq_lens = [int(value) for value in args.seq_lens.split(",")]
    backends = [name.strip() for name in args.backends.split(",") if name.strip()]

    print(
        f"device={device} dtype={dtype} model={raw.get('name', 'qwen2')} "
        f"heads={model_config.num_attention_heads}/{model_config.num_kv_heads} "
        f"head_dim={model_config.head_dim} batch={args.batch} block_size={args.block_size}"
    )
    print(f"seq_lens={seq_lens} backends={backends} warmup={args.warmup} repeat={args.repeat}")
    if args.dry_run:
        print("\ndry run: no CUDA work performed")
        return 0
    if device.type != "cuda":
        print("skip: paged decode benchmark needs a CUDA device (Triton kernel)", file=sys.stderr)
        return 0

    config = {
        "experiment": "paged_decode",
        "model": raw.get("name", "qwen2"),
        "heads": model_config.num_attention_heads,
        "kv_heads": model_config.num_kv_heads,
        "head_dim": model_config.head_dim,
        "batch": args.batch,
        "block_size": args.block_size,
        "seq_lens": seq_lens,
        "backends": backends,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "dtype": dtype_label(dtype),
        "device": str(device),
        "seed": args.seed,
    }
    suite = BenchmarkSuite(
        name=suite_name("paged_decode", args),
        config=config,
        device=str(device),
        out_root=args.out_root,
        model_name=raw.get("name", "qwen2"),
        dtype=dtype_label(dtype),
        persist=not args.no_write,
    )

    instantiated = {}
    for name in backends:
        try:
            instantiated[name] = build_attention_backend(name)
        except RuntimeError as exc:
            print(f"skip backend {name}: {exc}")

    print(f"\n{'seq':>6}{'backend':<14}{'p50 ms':>10}{'GB/s':>9}")
    itemsize = torch.tensor([], dtype=dtype).element_size()
    for seq_len in seq_lens:
        cache, metadata, q, kv_lens = _make_cache_and_metadata(
            seq_len=seq_len,
            batch=args.batch,
            block_size=args.block_size,
            model_config=model_config,
            dtype=dtype,
            device=device,
            seed=args.seed + seq_len,
        )
        scale = model_config.attention_scale
        for name, backend in instantiated.items():
            if getattr(backend, "supports_paged_cache", False):

                def fn(backend=backend, cache=cache, metadata=metadata, q=q, scale=scale):
                    return backend.forward_paged(q, cache, metadata=metadata, scale=scale, layer_idx=0)
            else:

                def fn(
                    backend=backend,
                    cache=cache,
                    metadata=metadata,
                    q=q,
                    scale=scale,
                    kv_lens=kv_lens,
                    seq_len=seq_len,
                ):
                    # Match the engine's optimized path: validation happens once in
                    # metadata.prepare, not inside every layer's read.
                    dense = cache.read(0, kv_lens, metadata.block_tables, length=seq_len, validate=False)
                    return backend.forward(q, dense.k, dense.v, metadata=metadata, scale=scale)

            try:
                latencies = measure_repeated(fn, warmup=args.warmup, iters=args.repeat, device=str(device))
            except (RuntimeError, torch.OutOfMemoryError) as exc:
                suite.record_failure(
                    str(exc),
                    phase="decode",
                    backend=name,
                    prompt_len=seq_len,
                    output_len=1,
                    batch_size=args.batch,
                    block_size=args.block_size,
                    label=f"{name}-seq{seq_len}",
                )
                print(f"{seq_len:>6}{name:<14}  ERROR: {str(exc)[:50]}")
                continue
            stats = summarize(latencies)
            kv_bytes = 2 * args.batch * model_config.num_kv_heads * seq_len * model_config.head_dim * itemsize
            bandwidth = kv_bytes / (stats["p50"] / 1e3) / 1e9
            suite.record(
                phase="decode",
                backend=name,
                prompt_len=seq_len,
                output_len=1,
                batch_size=args.batch,
                block_size=args.block_size,
                label=f"{name}-seq{seq_len}",
                latency_ms=stats["p50"],
                latency_p95_ms=stats["p95"],
                tokens_per_sec=1.0 / (stats["p50"] / 1e3),
                kv_bytes_read=kv_bytes,
                bandwidth_gbps=bandwidth,
                peak_memory_bytes=memory_snapshot(str(device)),
            )
            print(f"{seq_len:>6}{name:<14}{stats['p50']:>10.4f}{bandwidth:>9.0f}")

    notes = """# Paged decode attention: gather vs fused Triton kernel

## Question
Does reading the paged cache in place (Triton paged kernel) remove the per-layer
gather cost and beat `cache.read()` + dense attention?

## Method
One layer, batch 8, Qwen2-0.5B attention geometry, block size 16, paged cache with
contiguous per-request blocks.  `sdpa` uses the gather path; `triton_paged` reads the
block table directly.  CUDA-event timing, warmup 10, repeat 30 (configurable).

## Limitations
- Measures one layer; end-to-end serving is a separate experiment.
- The paged kernel still pays a block-table lookup per block and has one program per
  (batch, head); it is not expected to beat a tuned FlashAttention implementation.
- A single GPU/shape configuration; tune with `scripts/tune_triton_kernel.py`.
"""
    directory = suite.finalize(notes)
    if directory:
        print(f"\nwrote {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
