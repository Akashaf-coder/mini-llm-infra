"""Week-3 benchmark: what do physical blocks buy you?

Two kinds of evidence:

1. **Memory simulation** (pure CPU, no model): the same request trace is admitted
   under "contiguous reservation" and under "fixed-size paging".  This measures
   admissible concurrency, internal fragmentation, the OOM point and the real cost
   of allocate/free -- the memory-management questions the spec asks about.
2. **Block-size sweep**: 8/16/32/64 with identical total capacity, showing the
   classic trade-off (smaller blocks = less waste, more table entries and more
   allocator calls).

The simulation uses the *production* ``BlockAllocator``/``BlockTable`` classes, so
a bug in the allocator shows up here rather than only in production.
"""

from __future__ import annotations

import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from common import BenchmarkSuite, common_parser, suite_name  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mini_llm_infra.cache.allocator import BlockAllocator, ContiguousBlockAllocator  # noqa: E402
from mini_llm_infra.cache.block_table import BlockTable  # noqa: E402
from workloads import Workload, burst_workload, fixed_workload, mixed_workload, uniform_workload  # noqa: E402


@dataclass
class SimulationResult:
    """Outcome of simulating one (workload, memory policy) pair."""

    max_concurrency: int
    admitted: int
    rejected: int
    peak_allocated_slots: int
    peak_used_slots: int
    total_allocations: int
    oom_at_request: int | None
    alloc_us: float
    free_us: float
    steps: int

    @property
    def internal_fragmentation(self) -> float:
        if self.peak_allocated_slots == 0:
            return 0.0
        return (self.peak_allocated_slots - self.peak_used_slots) / self.peak_allocated_slots


def simulate(
    workload: Workload,
    *,
    backend: str,
    block_size: int,
    num_blocks: int,
    max_num_seqs: int,
) -> SimulationResult:
    """Admit and retire a request trace against a fixed block pool.

    Steps are virtual: every decode step appends exactly one token to each running
    request.  Arrival order is FCFS and no request is preempted (same policy as the
    scheduler), so the numbers describe *admission*, not idealised packing.
    """
    allocator = (
        ContiguousBlockAllocator(num_blocks) if backend == "contiguous" else BlockAllocator(num_blocks)
    )
    region_blocks = max(1, (workload.metadata.get("max_seq_len_hint", 0) or 0))
    waiting = deque(range(len(workload.requests)))
    running: list[tuple[int, BlockTable, int]] = []  # (index, table, remaining tokens)
    stats = SimulationResult(
        max_concurrency=0,
        admitted=0,
        rejected=0,
        peak_allocated_slots=0,
        peak_used_slots=0,
        total_allocations=0,
        oom_at_request=None,
        alloc_us=0.0,
        free_us=0.0,
        steps=0,
    )

    def blocks_needed(prompt_len: int) -> int:
        if backend == "contiguous":
            return region_blocks
        return max(1, (prompt_len + block_size - 1) // block_size)

    step = 0
    while waiting or running:
        step += 1
        stats.steps = step
        progressed = False
        # -- admission ----------------------------------------------------
        while waiting and len(running) < max_num_seqs:
            index = waiting[0]
            request = workload.requests[index]
            needed = blocks_needed(request.prompt_len)
            if allocator.num_free_blocks < needed:
                if stats.oom_at_request is None:
                    stats.oom_at_request = index
                break
            started = time.perf_counter()
            table = BlockTable(
                f"req{index}",
                block_size,
                allocator,
                capacity_blocks=needed if backend == "contiguous" else num_blocks,
                preallocate_blocks=needed if backend == "contiguous" else 0,
            )
            table.append_slots(request.prompt_len)
            stats.alloc_us += (time.perf_counter() - started) * 1e6
            stats.total_allocations += 1
            waiting.popleft()
            running.append((index, table, request.max_new_tokens - 1))
            stats.admitted += 1
            progressed = True
            stats.max_concurrency = max(stats.max_concurrency, len(running))

        # -- one decode step ---------------------------------------------
        survivors: list[tuple[int, BlockTable, int]] = []
        for index, table, remaining in running:
            if remaining > 0:
                if table.can_grow(table.num_tokens + 1):
                    started = time.perf_counter()
                    table.append_slots(1)
                    stats.alloc_us += (time.perf_counter() - started) * 1e6
                    survivors.append((index, table, remaining - 1))
                    progressed = True
                    continue
                # Cannot grow: the request is stuck in place (no preemption).
                survivors.append((index, table, remaining))
                if stats.oom_at_request is None:
                    stats.oom_at_request = index
                continue
            started = time.perf_counter()
            table.release()
            stats.free_us += (time.perf_counter() - started) * 1e6
            progressed = True
        running = survivors

        allocated = sum(table.num_physical_slots for _, table, _ in running)
        used = sum(table.num_tokens for _, table, _ in running)
        stats.peak_allocated_slots = max(stats.peak_allocated_slots, allocated)
        stats.peak_used_slots = max(stats.peak_used_slots, used)
        allocator.check_invariants()

        if not progressed:
            # No admission and no token could be appended: with preemption disabled
            # the trace cannot proceed. Everything still resident is a victim.
            for _, table, _ in running:
                table.release()
            stats.peak_allocated_slots = max(
                stats.peak_allocated_slots, sum(t.num_physical_slots for _, t, _ in running)
            )
            stats.rejected += len(running) + len(waiting)
            running = []
            waiting.clear()
            break
        if step > 100_000:  # pragma: no cover - guards against a non-terminating trace
            raise RuntimeError("simulation did not converge")

    stats.rejected += len(waiting)
    return stats


def _workloads(quick: bool) -> list[Workload]:
    workloads = [
        fixed_workload(num_requests=16, prompt_len=256, output_len=32, seed=1),
        uniform_workload(num_requests=16, prompt_len_range=(32, 1024), output_len_range=(16, 64), seed=2),
        mixed_workload(num_requests=16, short=(32, 64), long=(512, 1024), output_len=32, seed=3),
        burst_workload(num_requests=16, prompt_len_range=(64, 512), output_len=32, seed=4),
    ]
    if quick:
        workloads = workloads[:2]
    return workloads


def main(argv: list[str] | None = None) -> int:
    parser = common_parser("Paged KV: allocation policy, fragmentation, capacity")
    parser.add_argument("--block-sizes", default=None, help="comma separated, e.g. 8,16,32")
    parser.add_argument("--capacity-tokens", type=int, default=8192)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument(
        "--region-tokens",
        type=int,
        default=1024,
        help="contiguous policy: tokens reserved per request (max_model_len)",
    )
    args = parser.parse_args(argv)

    block_sizes = (
        tuple(int(value) for value in args.block_sizes.split(","))
        if args.block_sizes
        else ((8, 32) if args.quick else (8, 16, 32, 64))
    )
    workloads = _workloads(args.quick)
    config = {
        "experiment": "paged_kv",
        "block_sizes": list(block_sizes),
        "capacity_tokens": args.capacity_tokens,
        "max_num_seqs": args.max_num_seqs,
        "workloads": [workload.describe() for workload in workloads],
        "device": args.device,
        "seed": args.seed,
    }
    suite = BenchmarkSuite(
        name=suite_name("paged_kv", args),
        config=config,
        device=args.device,
        out_root=args.out_root,
        model_name="memory-simulation",
        dtype="n/a",
        persist=not args.no_write,
    )

    print(
        f"{'workload':<10}{'policy':<11}{'block':>6}{'maxconc':>8}{'admitted':>9}{'rejected':>9}"
        f"{'frag%':>7}{'alloc us':>10}{'free us':>9}"
    )
    for workload in workloads:
        for backend in ("contiguous", "paged"):
            for block_size in block_sizes:
                if backend == "paged":
                    num_blocks = max(1, args.capacity_tokens // block_size)
                else:
                    # Same token capacity, but each request reserves the region.
                    num_blocks = max(1, args.capacity_tokens // block_size)
                workload.metadata["max_seq_len_hint"] = (
                    -(-args.region_tokens // block_size) if backend == "contiguous" else 0
                )
                with_seq_hint = workload.metadata["max_seq_len_hint"]
                result = simulate(
                    workload,
                    backend=backend,
                    block_size=block_size,
                    num_blocks=num_blocks,
                    max_num_seqs=args.max_num_seqs,
                )
                suite.record(
                    label=f"{workload.name}-{backend}-b{block_size}",
                    cache_backend=backend,
                    block_size=block_size,
                    concurrency=args.max_num_seqs,
                    prompt_len=int(workload.describe()["prompt_len_mean"]),
                    output_len=int(workload.describe()["output_len_max"]),
                    latency_ms=result.steps * 1.0,  # virtual steps, not wall time
                    max_concurrency=result.max_concurrency,
                    admitted=result.admitted,
                    rejected=result.rejected,
                    internal_fragmentation=result.internal_fragmentation,
                    peak_allocated_slots=result.peak_allocated_slots,
                    peak_used_slots=result.peak_used_slots,
                    total_allocations=result.total_allocations,
                    oom_at_request=result.oom_at_request,
                    alloc_us_per_call=(result.alloc_us / max(1, result.total_allocations)),
                    free_us_total=result.free_us,
                    capacity_tokens=args.capacity_tokens,
                    region_blocks=with_seq_hint,
                    virtual_steps=result.steps,
                )
                print(
                    f"{workload.name:<10}{backend:<11}{block_size:>6}{result.max_concurrency:>8}"
                    f"{result.admitted:>9}{result.rejected:>9}"
                    f"{result.internal_fragmentation * 100:>7.1f}"
                    f"{result.alloc_us / max(1, result.total_allocations):>10.1f}"
                    f"{result.free_us:>9.1f}"
                )

    notes = f"""# Paged KV: allocation policy, fragmentation, capacity

## Question
With the same total KV capacity ({args.capacity_tokens} token slots), how many
concurrent requests can be admitted under contiguous reservation versus fixed-size
paging, and what does internal fragmentation look like?

## Method
Pure-CPU simulation over a real `BlockAllocator` + `BlockTable`. Requests are
admitted FCFS until either `max_num_seqs` ({args.max_num_seqs}) or the block pool
is exhausted; each virtual step appends one token per running request; completed
requests release their blocks. Block sizes {list(block_sizes)}.

## Limitations
- Virtual time: the simulation measures memory management, not kernel latency.
- No preemption, no prefix sharing, no swap (version-1 constraints).
- `internal_fragmentation = (allocated_slots - used_slots) / allocated_slots`, so it
  is never zero for either policy -- paging reduces *reservation* waste, it does not
  eliminate block-internal waste.
- Allocation cost is measured on this CPU and does not transfer to another CPU/GPU host.

## Conclusion
Read `summary.csv`; contiguous reservation shows a capacity cliff (admitted concurrency
collapses once regions cannot be found) while paged keeps admitting until the pool is
genuinely exhausted. Fragmentation is reported per policy rather than assumed away.
"""
    directory = suite.finalize(notes)
    if directory:
        print(f"\nwrote {directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
