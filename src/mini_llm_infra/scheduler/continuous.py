"""FCFS continuous batching scheduler.

Three modes share one implementation so the comparison in week 4 changes exactly
one thing -- admission policy:

* ``serial``     -- at most one request in flight; the queue is strictly FIFO.
* ``static``     -- a batch is admitted once and holds its slots until *every*
                    member finishes (classic static batching; long requests block
                    the batch, short ones leave holes).
* ``continuous`` -- decode slots are refilled from the waiting queue every step.

Budgets checked on every step: ``max_num_seqs`` (sequences), ``max_num_batched_tokens``
(tokens) and physical KV blocks.  No preemption in version 1: a request that
cannot grow waits (and is counted in ``starved_steps``) instead of being evicted.
"""

from __future__ import annotations

import math
import time
from collections import deque

import torch

from mini_llm_infra.cache.allocator import BlockAllocator
from mini_llm_infra.cache.block_table import BlockTable
from mini_llm_infra.cache.prefix_cache import PrefixCache
from mini_llm_infra.config import CacheConfig, SchedulerConfig
from mini_llm_infra.request import Request, RequestStatus
from mini_llm_infra.scheduler.base import (
    BaseScheduler,
    BatchingMode,
    BatchPlan,
    SchedulerOutput,
)
from mini_llm_infra.utils.logging import get_logger

logger = get_logger("scheduler")


class ContinuousScheduler(BaseScheduler):
    """FCFS scheduler with serial / static / continuous admission modes.

    Args:
        config: sequence and token budgets.
        cache_config: used for block geometry and the contiguous reservation size.
        allocator: shared physical block pool (owned by the engine).
        mode: admission strategy, see module docstring.
        max_stalled_steps: fail a request that cannot grow for this many steps,
            so a full pool produces a clear error instead of a hang.
        device: device for emitted slot/table tensors.
    """

    def __init__(
        self,
        config: SchedulerConfig,
        cache_config: CacheConfig,
        allocator: BlockAllocator,
        *,
        mode: BatchingMode = "continuous",
        max_stalled_steps: int = 512,
        device: torch.device | str = "cpu",
    ) -> None:
        if mode not in ("serial", "static", "continuous"):
            raise ValueError(f"unknown batching mode {mode!r}")
        if max_stalled_steps <= 0:
            raise ValueError("max_stalled_steps must be positive")
        self.config = config
        self.cache_config = cache_config
        self.allocator = allocator
        self.mode = mode
        self.max_stalled_steps = max_stalled_steps
        self.device = torch.device(device)
        self.chunked_prefill = bool(getattr(config, "chunked_prefill", False))
        self.enable_preemption = bool(getattr(config, "enable_preemption", False))
        self.enable_prefix_cache = bool(getattr(config, "enable_prefix_cache", False))
        if self.enable_prefix_cache and cache_config.backend != "paged":
            raise ValueError("enable_prefix_cache requires the paged cache backend")
        capacity = getattr(config, "prefix_cache_blocks", None)
        if self.enable_prefix_cache:
            capacity = capacity if capacity is not None else max(1, cache_config.num_blocks // 2)
            self.prefix_cache: PrefixCache | None = PrefixCache(cache_config.block_size, allocator, capacity)
        else:
            self.prefix_cache = None
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.step_index = 0
        # Experiment counters; exported in every SchedulerOutput.
        self.stats: dict[str, int] = {
            "admissions": 0,
            "admission_blocked_blocks": 0,
            "admission_blocked_budget": 0,
            "admission_blocked_seqs": 0,
            "starved_steps": 0,
            "decode_steps": 0,
            "prefill_steps": 0,
            "preemptions": 0,
            "prefix_hits": 0,
            "prefix_tokens_reused": 0,
            "prefix_blocks_reused": 0,
            "prefix_blocks_inserted": 0,
            "prefix_evictions": 0,
        }
        self._preempted_this_step: set[str] = set()
        self._stalled_this_step = 0
        self._reserve_tokens = cache_config.max_seq_len if cache_config.backend == "contiguous" else None
        self._max_blocks = (
            math.ceil(self._reserve_tokens / cache_config.block_size)
            if self._reserve_tokens is not None
            else cache_config.num_blocks
        )

    # -- queue management -------------------------------------------------
    def add_request(self, request: Request) -> None:
        if request.status != RequestStatus.WAITING:
            raise ValueError(
                f"request {request.request_id!r} must be WAITING to be scheduled, got {request.status.value}"
            )
        self.waiting.append(request)

    @property
    def num_waiting(self) -> int:
        return len(self.waiting)

    @property
    def num_running(self) -> int:
        return len(self.running)

    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free_blocks

    # -- scheduling -------------------------------------------------------
    def schedule(self, now: float = 0.0) -> SchedulerOutput:  # noqa: ARG002 - clock is injected by the engine
        started = time.perf_counter()
        self.step_index += 1
        budget = self.config.max_num_batched_tokens
        decode_entries: list[tuple[Request, torch.Tensor]] = []
        prefill_entries: list[tuple[Request, torch.Tensor]] = []

        self._stalled_this_step = 0
        self._preempted_this_step = set()
        if self.prefix_cache is not None:
            for request in list(self.running):
                if request.prefill_tokens_done >= request.num_prompt_tokens:
                    self._maybe_cache_prefix(request)
        budget = self._plan_decode(budget, decode_entries)
        # A static batch is formed once and pinned; serial allows one request total.
        can_admit = not (self.mode in ("serial", "static") and any(not r.is_finished for r in self.running))
        budget = self._plan_prefill(budget, prefill_entries, can_admit=can_admit)

        decode_plan = self._build_plan("decode", decode_entries) if decode_entries else None
        prefill_plan = self._build_plan("prefill", prefill_entries) if prefill_entries else None
        if decode_plan is not None:
            self.stats["decode_steps"] += 1
        if prefill_plan is not None:
            self.stats["prefill_steps"] += 1

        return SchedulerOutput(
            step_index=self.step_index,
            prefill=prefill_plan,
            decode=decode_plan,
            num_scheduled_tokens=(prefill_plan.num_tokens if prefill_plan else 0)
            + (decode_plan.num_tokens if decode_plan else 0),
            num_waiting=len(self.waiting),
            num_running=len(self.running),
            num_free_blocks=self.allocator.num_free_blocks,
            schedule_ms=(time.perf_counter() - started) * 1e3,
            num_stalled=self._stalled_this_step,
            stats=dict(self.stats),
        )

    def _plan_decode(self, budget: int, entries: list[tuple[Request, torch.Tensor]]) -> int:
        """Reserve one slot per running request; FCFS order, budget permitting."""
        for request in list(self.running):
            if request.is_finished:
                continue
            if request not in self.running:
                # An earlier preemption in this loop may have removed this request
                # from the running set (it is now waiting for recompute).
                continue
            if request.needs_prefill:
                # A chunked prefill is not ready to decode yet; its next chunk
                # is scheduled below by _plan_prefill.
                continue
            if budget < 1:
                break
            block_table = request.block_table
            if block_table is None:
                raise RuntimeError(
                    f"running request {request.request_id!r} has no block table; "
                    "internal scheduler invariant violated"
                )
            while (
                self.enable_preemption
                and not block_table.can_grow(block_table.num_tokens + 1)
                and self._preempt_one(request, entries)
            ):
                pass
            if not block_table.can_grow(block_table.num_tokens + 1):
                request.stalled_steps += 1
                self._stalled_this_step += 1
                self.stats["starved_steps"] += 1
                if request.stalled_steps >= self.max_stalled_steps:
                    raise RuntimeError(
                        f"request {request.request_id!r} could not grow its KV cache for "
                        f"{request.stalled_steps} consecutive steps "
                        f"(free blocks={self.allocator.num_free_blocks}); the pool is exhausted "
                        "and preemption is disabled"
                    )
                logger.warning(
                    "request %s stalled: KV pool exhausted (free_blocks=%d)",
                    request.request_id,
                    self.allocator.num_free_blocks,
                )
                continue
            slots = block_table.append_slots(1)
            request.stalled_steps = 0
            request.num_decode_steps += 1
            entries.append((request, slots))
            budget -= 1
        return budget

    def _plan_prefill(
        self, budget: int, entries: list[tuple[Request, torch.Tensor]], *, can_admit: bool
    ) -> int:
        """Admit waiting requests, FCFS, while all three budgets allow."""
        seq_limit = 1 if self.mode == "serial" else self.config.max_num_seqs

        # Finish prompts that were split across steps before admitting new work.
        for request in list(self.running):
            if budget <= 0:
                break
            if request.is_finished or not request.needs_prefill:
                continue
            start = request.prefill_tokens_done
            remaining = request.num_prompt_tokens - start
            chunk_len = min(remaining, budget) if self.chunked_prefill else remaining
            if chunk_len <= 0:
                continue
            if request.block_table is None:
                raise RuntimeError(
                    f"running request {request.request_id!r} has no block table during chunked prefill"
                )
            slots = request.block_table.slots_for(start, start + chunk_len)
            request.prefill_tokens_done += chunk_len
            request.num_prefill_steps += 1
            entries.append((request, slots))
            budget -= chunk_len

        if not can_admit:
            return budget
        while self.waiting:
            if len(self.running) >= seq_limit:
                if self.waiting:
                    self.stats["admission_blocked_seqs"] += 1
                break
            request = self.waiting[0]
            if request.request_id in self._preempted_this_step:
                break
            prompt_len = request.num_prompt_tokens
            prefix_blocks: list[int] = []
            matched_tokens = 0
            if self.prefix_cache is not None:
                prefix_blocks, matched_tokens = self.prefix_cache.lookup(request.prompt_token_ids)
                # Leave at least one prompt token to compute logits from; never
                # reuse a partial final block.
                max_match = ((prompt_len - 1) // self.cache_config.block_size) * self.cache_config.block_size
                matched_tokens = min(matched_tokens, max_match)
                prefix_blocks = prefix_blocks[: matched_tokens // self.cache_config.block_size]
            remaining_prompt = prompt_len - matched_tokens
            if self.chunked_prefill:
                if budget < 1:
                    self.stats["admission_blocked_budget"] += 1
                    break
                chunk_len = min(remaining_prompt, budget)
            else:
                if remaining_prompt > budget:
                    self.stats["admission_blocked_budget"] += 1
                    break
                chunk_len = remaining_prompt
            needed_blocks = self._blocks_for(prompt_len) - len(prefix_blocks)
            if self.allocator.num_free_blocks < needed_blocks:
                self.stats["admission_blocked_blocks"] += 1
                logger.debug(
                    "admission blocked for %s: needs %d new blocks, %d free",
                    request.request_id,
                    needed_blocks,
                    self.allocator.num_free_blocks,
                )
                break

            block_table = self._make_block_table(request, prefix_blocks=prefix_blocks)
            request.block_table = block_table
            block_table.append_slots(prompt_len - matched_tokens)  # reserve the suffix now
            slots = block_table.slots_for(matched_tokens, matched_tokens + chunk_len)
            self.waiting.popleft()
            request.mark_running()
            request.prefill_tokens_done = matched_tokens + chunk_len
            request.num_prefill_steps += 1
            self.running.append(request)
            self.stats["admissions"] += 1
            if matched_tokens:
                self.stats["prefix_hits"] += 1
                self.stats["prefix_tokens_reused"] += matched_tokens
                self.stats["prefix_blocks_reused"] += len(prefix_blocks)
            entries.append((request, slots))
            budget -= chunk_len
        return budget

    def _maybe_cache_prefix(self, request: Request) -> None:
        """Publish completed prompt blocks of a request (called after its forward)."""
        if self.prefix_cache is None or request.prefix_cache_registered:
            return
        if request.block_table is None or request.prefill_tokens_done < request.num_prompt_tokens:
            return
        before = self.prefix_cache.stats["evictions"]
        inserted = self.prefix_cache.insert(request.prompt_token_ids, request.block_table)
        self.stats["prefix_blocks_inserted"] += inserted
        self.stats["prefix_evictions"] += self.prefix_cache.stats["evictions"] - before
        request.prefix_cache_registered = True

    def _preempt_one(self, current: Request, entries: list[tuple[Request, torch.Tensor]]) -> bool:
        """Evict one running request (recompute policy) to make room for decode.

        A victim may already have been scheduled earlier in this same decode pass.
        In that case its scheduled entry is rolled back before its blocks are
        released: the scheduler has not returned the plan yet, so no forward ran
        and no token was committed for that entry.
        """
        for victim in reversed(list(self.running)):
            if victim is current or victim.is_finished or victim.block_table is None:
                continue
            victim.block_table.release()
            victim.block_table = None
            self.running.remove(victim)
            entries[:] = [(request, slots) for request, slots in entries if request is not victim]
            victim.reset_for_preemption()
            self.waiting.append(victim)
            self._preempted_this_step.add(victim.request_id)
            self.stats["preemptions"] += 1
            logger.info(
                "preempted request %s to make room for %s (free_blocks=%d)",
                victim.request_id,
                current.request_id,
                self.allocator.num_free_blocks,
            )
            return True
        return False

    # -- block accounting -------------------------------------------------
    def _blocks_for(self, num_tokens: int) -> int:
        if self._reserve_tokens is not None:
            return self._max_blocks
        return math.ceil(num_tokens / self.cache_config.block_size)

    def _make_block_table(self, request: Request, *, prefix_blocks: list[int] | None = None) -> BlockTable:
        if self._reserve_tokens is not None:
            return BlockTable(
                request.request_id,
                self.cache_config.block_size,
                self.allocator,
                capacity_blocks=self._max_blocks,
                preallocate_blocks=self._max_blocks,
            )
        return BlockTable(
            request.request_id,
            self.cache_config.block_size,
            self.allocator,
            capacity_blocks=min(self.cache_config.num_blocks, self._max_blocks),
            prefix_blocks=prefix_blocks,
        )

    def _build_plan(self, phase: str, entries: list[tuple[Request, torch.Tensor]]) -> BatchPlan:
        requests = [request for request, _ in entries]
        slot_mapping = torch.cat([slots for _, slots in entries]).to(self.device)
        if phase == "prefill":
            q_lens = torch.tensor([int(slots.numel()) for _, slots in entries], dtype=torch.long)
            kv_lens = torch.tensor([request.prefill_tokens_done for request in requests], dtype=torch.long)
            token_starts = [request.prefill_tokens_done - int(slots.numel()) for request, slots in entries]
        else:
            q_lens = torch.ones(len(requests), dtype=torch.long)
            kv_lens = torch.tensor(
                [request.block_table.num_tokens for request in requests],  # type: ignore[union-attr]
                dtype=torch.long,
            )
            token_starts = None
        block_tables = None
        if self.cache_config.backend == "paged":
            max_blocks = max(request.block_table.num_blocks for request in requests)  # type: ignore[union-attr]
            block_tables = torch.stack(
                [
                    request.block_table.block_table_tensor(max_blocks)  # type: ignore[union-attr]
                    for request in requests
                ]
            ).to(self.device)
        return BatchPlan(
            phase=phase,  # type: ignore[arg-type]
            requests=requests,
            slot_mapping=slot_mapping,
            q_lens=q_lens,
            kv_lens=kv_lens,
            block_tables=block_tables,
            token_starts=token_starts,
        )

    # -- completion -------------------------------------------------------
    def finish_request(self, request: Request, now: float = 0.0) -> None:  # noqa: ARG002 - interface parity
        """Release KV blocks for a finished request and drop it from the running set."""
        if self.prefix_cache is not None:
            self._maybe_cache_prefix(request)
        if request.block_table is not None:
            request.block_table.check_invariants()
            request.block_table.release()
            request.block_table = None
        if request in self.running:
            self.running.remove(request)
        request.stalled_steps = 0

    def abort_request(self, request_id: str, now: float = 0.0) -> bool:
        for request in list(self.waiting):
            if request.request_id == request_id:
                self.waiting.remove(request)
                request.mark_failed("aborted before scheduling", now)
                return True
        for request in list(self.running):
            if request.request_id == request_id:
                if request.block_table is not None:
                    request.block_table.release()
                    request.block_table = None
                self.running.remove(request)
                request.mark_failed("aborted while running", now)
                return True
        return False

    def drain_finished(self, now: float = 0.0) -> list[Request]:
        """Free blocks of finished requests.

        Continuous/serial mode frees immediately; static mode keeps the batch
        pinned until every member is done (that is the behaviour being measured).
        """
        released: list[Request] = []
        if self.mode == "static" and any(not r.is_finished for r in self.running):
            return released
        for request in list(self.running):
            if request.is_finished:
                self.finish_request(request, now)
                released.append(request)
        return released

    def reset(self) -> None:
        """Return to the empty state (used between benchmark repeats)."""
        self.waiting.clear()
        self.running.clear()
        self._preempted_this_step.clear()
        self.step_index = 0
        if self.prefix_cache is not None:
            self.prefix_cache.reset()
        self.allocator.reset()
        for key in self.stats:
            self.stats[key] = 0
