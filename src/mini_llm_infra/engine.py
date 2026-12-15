"""Inference engine: orchestration only.

The engine owns no tensor maths.  Each :meth:`step` follows the same four stages:

1. ask the scheduler which requests (and which physical slots) run now;
2. assemble padded inputs (prefill plan, then decode plan);
3. run the forwards and sample one token per scheduled request;
4. update request state, release finished blocks, emit ``RequestOutput``.

Timing is taken from an injectable clock so scheduler behaviour can be tested
deterministically with a fake clock.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch

from mini_llm_infra.cache import build_block_allocator, build_kv_cache
from mini_llm_infra.cache.base import KVCache
from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.request import (
    FinishReason,
    GenerateRequest,
    Request,
    RequestMetrics,
    RequestOutput,
    SamplingParams,
    new_request_id,
)
from mini_llm_infra.runner.input_builder import InputBuilder, ModelInput
from mini_llm_infra.runner.model_runner import ModelRunner
from mini_llm_infra.sampling import Sampler
from mini_llm_infra.scheduler.base import BatchingMode
from mini_llm_infra.scheduler.continuous import ContinuousScheduler
from mini_llm_infra.utils.device import resolve_device
from mini_llm_infra.utils.logging import get_logger
from mini_llm_infra.utils.seed import make_generator

logger = get_logger("engine")


@dataclass
class EngineStats:
    """Cumulative engine counters (exported to benchmark CSV/JSON)."""

    steps: int = 0
    prefill_steps: int = 0
    decode_steps: int = 0
    scheduled_tokens: int = 0
    finished_requests: int = 0
    failed_requests: int = 0
    scheduler_ms: float = 0.0
    prefill_ms: float = 0.0
    decode_ms: float = 0.0
    sampling_ms: float = 0.0
    padding_waste_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": self.steps,
            "prefill_steps": self.prefill_steps,
            "decode_steps": self.decode_steps,
            "scheduled_tokens": self.scheduled_tokens,
            "finished_requests": self.finished_requests,
            "failed_requests": self.failed_requests,
            "scheduler_ms": self.scheduler_ms,
            "prefill_ms": self.prefill_ms,
            "decode_ms": self.decode_ms,
            "sampling_ms": self.sampling_ms,
            "padding_waste_tokens": self.padding_waste_tokens,
        }


class InferenceEngine:
    """Single-process request scheduler + model executor.

    Args:
        model: transformer to run.
        cache: KV cache; ``None`` is rejected because the engine is a
            cache-based executor (use ``generation.py`` for the reference path).
        cache_config: block geometry, needed by the scheduler for reservations.
        scheduler_config: budgets.
        tokenizer: optional HF tokenizer used for ``str`` prompts and text output.
        batching_mode: ``serial`` / ``static`` / ``continuous``.
        clock: monotonic seconds provider (injectable for tests).
        sampler: token sampler (default: greedy + seeded sampling).
        pad_token_id: padding id; 0 unless the tokenizer says otherwise.
        max_num_seqs: overrides ``scheduler_config.max_num_seqs`` for the cache.
    """

    def __init__(
        self,
        model: CausalLMModel,
        cache: KVCache,
        cache_config: CacheConfig,
        scheduler_config: SchedulerConfig,
        *,
        tokenizer: Any | None = None,
        batching_mode: BatchingMode = "continuous",
        clock: Callable[[], float] = time.perf_counter,
        sampler: Sampler | None = None,
        pad_token_id: int = 0,
        max_stalled_steps: int = 512,
        use_cuda_graph: bool = False,
    ) -> None:
        self.model = model
        self.cache = cache
        self.cache_config = cache_config
        self.scheduler_config = scheduler_config
        self.tokenizer = tokenizer
        self.batching_mode = batching_mode
        self.clock = clock
        self.sampler = sampler or Sampler()
        self.pad_token_id = pad_token_id

        device = resolve_device(model.device)
        self.allocator = build_block_allocator(cache_config)
        self.scheduler = ContinuousScheduler(
            scheduler_config,
            cache_config,
            self.allocator,
            mode=batching_mode,
            max_stalled_steps=max_stalled_steps,
            device=device,
        )
        self.runner = ModelRunner(model, cache, use_cuda_graph=use_cuda_graph)
        self.input_builder = InputBuilder(pad_token_id=pad_token_id, device=device)
        self.stats = EngineStats()

        self._requests: dict[str, Request] = {}
        self._outputs: dict[str, RequestOutput] = {}
        self._generators: dict[str, torch.Generator] = {}
        self._prefill_ms: dict[str, float] = {}

    # -- construction -----------------------------------------------------
    @classmethod
    def from_config(
        cls,
        model_config: ModelConfig,
        cache_config: CacheConfig,
        scheduler_config: SchedulerConfig,
        *,
        attention_backend: str = "eager",
        dtype: torch.dtype | None = None,
        tokenizer: Any | None = None,
        batching_mode: BatchingMode = "continuous",
        clock: Callable[[], float] = time.perf_counter,
        model: CausalLMModel | None = None,
        max_stalled_steps: int = 512,
        use_cuda_graph: bool = False,
    ) -> InferenceEngine:
        """Build model + cache + scheduler from configuration objects."""
        device = resolve_device(cache_config.device)
        model = model or CausalLMModel(
            model_config, attention_backend=attention_backend, device=device, dtype=dtype
        )
        cache = build_kv_cache(cache_config, model_config)
        return cls(
            model,
            cache,
            cache_config,
            scheduler_config,
            tokenizer=tokenizer,
            batching_mode=batching_mode,
            clock=clock,
            max_stalled_steps=max_stalled_steps,
            use_cuda_graph=use_cuda_graph,
        )

    # -- request lifecycle ------------------------------------------------
    def add_request(
        self,
        prompt: str | list[int],
        sampling_params: SamplingParams,
        request_id: str | None = None,
    ) -> str:
        """Enqueue one request and return its id.

        ``str`` prompts require a tokenizer on the engine; token ids are used
        verbatim (no BOS insertion -- the caller owns chat templates).
        """
        tokens = self._tokenize(prompt)
        request = Request(
            request_id=request_id or new_request_id(),
            prompt_token_ids=tokens,
            sampling_params=sampling_params,
            arrival_time=self.clock(),
        )
        if request.request_id in self._requests:
            raise ValueError(f"duplicate request_id {request.request_id!r}")
        self._requests[request.request_id] = request
        if not sampling_params.is_greedy:
            self._generators[request.request_id] = make_generator(
                sampling_params.seed, device=torch.device("cpu")
            )
        self.scheduler.add_request(request)
        logger.debug("added request %s (prompt=%d tokens)", request.request_id, request.num_prompt_tokens)
        return request.request_id

    def abort_request(self, request_id: str) -> bool:
        """Cancel a request; returns ``False`` when it is unknown or already done."""
        request = self._requests.get(request_id)
        if request is None or request.is_finished:
            return False
        aborted = self.scheduler.abort_request(request_id, self.clock())
        if aborted:
            self.stats.failed_requests += 1
        return aborted

    def has_unfinished_requests(self) -> bool:
        if self.scheduler.num_waiting:
            return True
        return any(not request.is_finished for request in self.scheduler.running)

    # -- one scheduling step ----------------------------------------------
    def step(self) -> list[RequestOutput]:
        """Run one scheduling step; returns requests finished in this step."""
        now = self.clock()
        output = self.scheduler.schedule(now)
        self.stats.steps += 1
        self.stats.scheduler_ms += output.schedule_ms
        self.stats.scheduled_tokens += output.num_scheduled_tokens

        if output.is_empty and self.has_unfinished_requests() and output.num_stalled == 0:
            raise RuntimeError(
                "scheduler scheduled no work while requests remain pending; check that "
                f"max_num_batched_tokens={self.scheduler_config.max_num_batched_tokens} can fit "
                "the longest prompt and that KV blocks are available"
            )

        finished: list[RequestOutput] = []
        if output.prefill is not None:
            finished.extend(self._run_plan(output.prefill, is_prefill=True))
        if output.decode is not None:
            finished.extend(self._run_plan(output.decode, is_prefill=False))

        self.scheduler.drain_finished(self.clock())
        return finished

    def _run_plan(self, plan: Any, *, is_prefill: bool) -> list[RequestOutput]:
        batch: ModelInput = self.input_builder.build(plan)
        started = self.clock()
        try:
            logits = self.runner.prefill(batch) if is_prefill else self.runner.decode(batch)
        except Exception:
            # Never leave half-reserved blocks behind when a forward fails.
            for request in plan.requests:
                if not request.is_finished:
                    request.mark_failed("forward pass raised; see server log", self.clock())
                    self.stats.failed_requests += 1
            self.scheduler.drain_finished(self.clock())
            raise
        ended = self.clock()
        elapsed_ms = (ended - started) * 1e3

        if is_prefill:
            self.stats.prefill_steps += 1
            self.stats.prefill_ms += elapsed_ms
            self.stats.padding_waste_tokens += max(0, batch.batch_size * batch.seq_len - plan.num_tokens)
            for request in plan.requests:
                if request.admitted_time is None:
                    request.admitted_time = started
                self._prefill_ms[request.request_id] = (
                    self._prefill_ms.get(request.request_id, 0.0) + elapsed_ms
                )
        else:
            self.stats.decode_steps += 1
            self.stats.decode_ms += elapsed_ms

        # A chunked-prefill step may contain rows whose prompt is not complete yet.
        # Those rows still run the forward pass (to fill their KV chunk) but must not
        # sample or append a token until the final prompt chunk.
        sample_rows = (
            [
                row
                for row, request in enumerate(plan.requests)
                if request.prefill_tokens_done >= request.num_prompt_tokens
            ]
            if is_prefill
            else list(range(len(plan.requests)))
        )
        if not sample_rows:
            return []
        sample_logits = logits if len(sample_rows) == len(plan.requests) else logits[sample_rows]
        sample_requests = [plan.requests[row] for row in sample_rows]
        sample_started = self.clock()
        generators = [self._generators.get(request.request_id) for request in sample_requests]
        tokens = self.sampler.sample(
            sample_logits, [request.sampling_params for request in sample_requests], generators
        )
        token_time = self.clock()
        self.stats.sampling_ms += (token_time - sample_started) * 1e3

        finished: list[RequestOutput] = []
        for request, token in zip(sample_requests, tokens, strict=True):
            request.append_output_token(token, token_time)
            if request.should_stop:
                request.mark_finished(
                    FinishReason.STOP
                    if request.output_token_ids[-1] in request.sampling_params.stop_token_ids
                    else FinishReason.LENGTH,
                    token_time,
                )
                finished.append(self._build_output(request))
                self.stats.finished_requests += 1
        return finished

    # -- bulk generation ---------------------------------------------------
    def generate(
        self,
        requests: Iterable[GenerateRequest],
        *,
        max_steps: int = 1_000_000,
    ) -> list[RequestOutput]:
        """Run a workload to completion and return outputs in completion order."""
        submitted = list(requests)
        for item in submitted:
            self.add_request(item.prompt, item.sampling_params, item.request_id)
        results: list[RequestOutput] = []
        steps = 0
        while self.has_unfinished_requests():
            results.extend(self.step())
            steps += 1
            if steps > max_steps:
                raise RuntimeError(
                    f"generation did not finish within {max_steps} steps; "
                    f"waiting={self.scheduler.num_waiting} running={self.scheduler.num_running}"
                )
        for request_id, request in self._requests.items():
            if not request.is_finished:
                raise RuntimeError(f"request {request_id!r} still unfinished after generation loop")
        return results

    # -- outputs -----------------------------------------------------------
    def _build_output(self, request: Request) -> RequestOutput:
        tokens = list(request.output_token_ids)
        text = None
        if self.tokenizer is not None:
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        metrics = RequestMetrics(
            arrival_time=request.arrival_time,
            first_token_time=request.first_token_time(),
            finish_time=request.finish_time,
            ttft_ms=request.time_to_first_token_ms(),
            tpot_ms=request.time_per_output_token_ms(),
            e2e_ms=request.e2e_latency_ms(),
            num_prompt_tokens=request.num_prompt_tokens,
            num_output_tokens=request.num_output_tokens,
            queue_wait_ms=(
                (request.admitted_time - request.arrival_time) * 1e3
                if request.admitted_time is not None
                else None
            ),
            prefill_ms=self._prefill_ms.get(request.request_id),
            decode_steps=request.num_decode_steps,
        )
        output = RequestOutput(
            request_id=request.request_id,
            prompt_token_ids=list(request.prompt_token_ids),
            output_token_ids=tokens,
            finish_reason=request.finish_reason or FinishReason.LENGTH,
            metrics=metrics,
            text=text,
            error=request.error,
        )
        self._outputs[request.request_id] = output
        return output

    # -- helpers -----------------------------------------------------------
    def _tokenize(self, prompt: str | list[int]) -> list[int]:
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError(
                    "string prompts require a tokenizer; pass token id lists or construct the "
                    "engine with a Hugging Face tokenizer"
                )
            tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            if not tokens:
                raise ValueError("prompt tokenised to an empty sequence")
            return [int(token) for token in tokens]
        if isinstance(prompt, (list, tuple)):
            if not prompt:
                raise ValueError("prompt token ids must not be empty")
            return [int(token) for token in prompt]
        raise TypeError(f"prompt must be str or list[int], got {type(prompt).__name__}")

    def request(self, request_id: str) -> Request:
        try:
            return self._requests[request_id]
        except KeyError as exc:
            raise KeyError(f"unknown request_id {request_id!r}") from exc

    def outputs(self) -> dict[str, RequestOutput]:
        return dict(self._outputs)

    def reset(self) -> None:
        """Clear all request state, blocks and cache contents (benchmark reuse)."""
        self.scheduler.reset()
        self.cache.reset()
        self._requests.clear()
        self._outputs.clear()
        self._generators.clear()
        self._prefill_ms.clear()
        self.stats = EngineStats()
