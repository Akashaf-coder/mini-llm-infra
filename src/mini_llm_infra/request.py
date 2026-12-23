"""Request, sampling parameters and output records.

A :class:`Request` is the unit of state the scheduler manipulates.  Its status
transitions are checked: the engine must not "resurrect" a finished request, and
this class raises immediately if a caller tries to.

Timestamps are *injected* (the engine passes its clock) rather than read from the
wall clock here, so scheduler tests are deterministic.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from mini_llm_infra.cache.block_table import BlockTable


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"


class FinishReason(str, Enum):
    LENGTH = "length"
    STOP = "stop"
    ABORTED = "aborted"
    ERROR = "error"


_ALLOWED_TRANSITIONS: dict[RequestStatus, frozenset[RequestStatus]] = {
    RequestStatus.WAITING: frozenset({RequestStatus.RUNNING, RequestStatus.FAILED}),
    RequestStatus.RUNNING: frozenset({RequestStatus.WAITING, RequestStatus.FINISHED, RequestStatus.FAILED}),
    RequestStatus.FINISHED: frozenset(),
    RequestStatus.FAILED: frozenset(),
}


@dataclass(frozen=True)
class SamplingParams:
    """Decoding parameters for one request.

    ``temperature == 0`` means greedy argmax.  ``top_k``/``top_p`` are applied
    only when sampling stochastically.  ``seed`` seeds a *per-request* generator,
    so results are reproducible regardless of batch composition.
    """

    max_new_tokens: int
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None
    stop_token_ids: tuple[int, ...] = ()
    seed: int = 0

    def __post_init__(self) -> None:
        if self.max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be positive, got {self.max_new_tokens}")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1 or None, got {self.top_k}")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1] or None, got {self.top_p}")
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        for token_id in self.stop_token_ids:
            if token_id < 0:
                raise ValueError(f"stop_token_ids must be non-negative, got {token_id}")

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_k": self.top_k,
            "top_p": self.top_p,
            "stop_token_ids": list(self.stop_token_ids),
            "seed": self.seed,
        }


@dataclass
class Request:
    """A single generation request and its bookkeeping.

    Attributes:
        request_id: unique id (generated when the client does not supply one).
        prompt_token_ids: tokenised prompt, length >= 1.
        sampling_params: decoding configuration.
        output_token_ids: tokens produced so far.
        status: lifecycle state; see :class:`RequestStatus`.
        arrival_time: clock value when the request entered the queue.
        block_table: physical KV blocks owned by this request (scheduler-owned).
        token_times: clock value at which each output token became available.
    """

    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    output_token_ids: list[int] = field(default_factory=list)
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = 0.0
    admitted_time: float | None = None
    finish_time: float | None = None
    finish_reason: FinishReason | None = None
    block_table: BlockTable | None = None
    token_times: list[float] = field(default_factory=list)
    num_prefill_steps: int = 0
    num_decode_steps: int = 0
    stalled_steps: int = 0
    error: str | None = None
    prefill_tokens_done: int = 0
    prefix_cache_registered: bool = False

    def __post_init__(self) -> None:
        if not self.request_id:
            raise ValueError("request_id must be a non-empty string")
        if not self.prompt_token_ids:
            raise ValueError(f"request {self.request_id!r}: prompt_token_ids must not be empty")
        if any(not isinstance(t, int) or t < 0 for t in self.prompt_token_ids):
            raise TypeError(f"request {self.request_id!r}: prompt tokens must be non-negative ints")

    # -- geometry ---------------------------------------------------------
    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def num_tokens(self) -> int:
        return self.num_prompt_tokens + self.num_output_tokens

    @property
    def is_finished(self) -> bool:
        return self.status in (RequestStatus.FINISHED, RequestStatus.FAILED)

    @property
    def needs_prefill(self) -> bool:
        """True while a chunked prompt still has unprocessed tokens."""
        return self.prefill_tokens_done < self.num_prompt_tokens

    @property
    def should_stop(self) -> bool:
        """True when the request has produced its last token."""
        if self.num_output_tokens >= self.sampling_params.max_new_tokens:
            return True
        return (
            bool(self.output_token_ids) and self.output_token_ids[-1] in self.sampling_params.stop_token_ids
        )

    # -- lifecycle --------------------------------------------------------
    def transition_to(self, status: RequestStatus) -> None:
        if status == self.status:
            raise ValueError(f"request {self.request_id!r} is already {status.value}")
        if status not in _ALLOWED_TRANSITIONS[self.status]:
            raise RuntimeError(
                f"illegal status transition for request {self.request_id!r}: "
                f"{self.status.value} -> {status.value}"
            )
        self.status = status

    def mark_running(self) -> None:
        self.transition_to(RequestStatus.RUNNING)

    def mark_finished(self, reason: FinishReason, now: float) -> None:
        self.transition_to(RequestStatus.FINISHED)
        self.finish_reason = reason
        self.finish_time = now

    def mark_failed(self, reason: str, now: float) -> None:
        self.transition_to(RequestStatus.FAILED)
        self.error = reason
        self.finish_reason = FinishReason.ERROR
        self.finish_time = now

    # -- token bookkeeping -------------------------------------------------
    def last_token_id(self) -> int:
        """Token to feed into the next decode step."""
        if self.output_token_ids:
            return self.output_token_ids[-1]
        return self.prompt_token_ids[-1]

    def append_output_token(self, token_id: int, now: float) -> None:
        if self.status != RequestStatus.RUNNING:
            raise RuntimeError(
                f"cannot append a token to request {self.request_id!r} in status {self.status.value}"
            )
        self.output_token_ids.append(token_id)
        self.token_times.append(now)

    def reset_for_preemption(self) -> None:
        """Recompute policy: drop generated state and return to the waiting queue.

        Used only by the optional preemption path.  The KV blocks are released by
        the scheduler before this call; the request will be re-prefilled from its
        original prompt (recompute rather than swap).
        """
        if self.status != RequestStatus.RUNNING:
            raise RuntimeError(f"cannot preempt request {self.request_id!r} in status {self.status.value}")
        self.transition_to(RequestStatus.WAITING)
        self.block_table = None
        self.output_token_ids.clear()
        self.token_times.clear()
        self.prefill_tokens_done = 0
        self.prefix_cache_registered = False
        self.num_prefill_steps = 0
        self.num_decode_steps = 0
        self.stalled_steps = 0
        self.admitted_time = None
        self.finish_time = None
        self.finish_reason = None
        self.error = None

    def first_token_time(self) -> float | None:
        return self.token_times[0] if self.token_times else None

    def time_to_first_token_ms(self) -> float | None:
        if not self.token_times:
            return None
        return (self.token_times[0] - self.arrival_time) * 1e3

    def inter_token_latencies_ms(self) -> list[float]:
        """ITL samples: gaps between consecutive output tokens."""
        return [
            (later - earlier) * 1e3
            for earlier, later in zip(self.token_times, self.token_times[1:], strict=False)
        ]

    def time_per_output_token_ms(self) -> float | None:
        """Mean ITL after the first token (TPOT); ``None`` with < 2 tokens."""
        itls = self.inter_token_latencies_ms()
        if not itls:
            return None
        return sum(itls) / len(itls)

    def e2e_latency_ms(self) -> float | None:
        if self.finish_time is None:
            return None
        return (self.finish_time - self.arrival_time) * 1e3

    def __repr__(self) -> str:
        return (
            f"Request({self.request_id!r}, prompt={self.num_prompt_tokens}, "
            f"out={self.num_output_tokens}, status={self.status.value})"
        )


def new_request_id(prefix: str = "req") -> str:
    return f"{prefix}-{uuid.uuid4().hex[:12]}"


@dataclass(frozen=True)
class GenerateRequest:
    """Input record for ``InferenceEngine.generate``."""

    prompt: str | list[int]
    sampling_params: SamplingParams
    request_id: str | None = None


@dataclass(frozen=True)
class RequestMetrics:
    """Per-request timing summary returned to the client and written to CSV."""

    arrival_time: float
    first_token_time: float | None
    finish_time: float | None
    ttft_ms: float | None
    tpot_ms: float | None
    e2e_ms: float | None
    num_prompt_tokens: int
    num_output_tokens: int
    queue_wait_ms: float | None
    prefill_ms: float | None
    decode_steps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "arrival_time": self.arrival_time,
            "first_token_time": self.first_token_time,
            "finish_time": self.finish_time,
            "ttft_ms": self.ttft_ms,
            "tpot_ms": self.tpot_ms,
            "e2e_ms": self.e2e_ms,
            "num_prompt_tokens": self.num_prompt_tokens,
            "num_output_tokens": self.num_output_tokens,
            "queue_wait_ms": self.queue_wait_ms,
            "prefill_ms": self.prefill_ms,
            "decode_steps": self.decode_steps,
        }


@dataclass(frozen=True)
class RequestOutput:
    """What the client receives when a request finishes."""

    request_id: str
    prompt_token_ids: list[int]
    output_token_ids: list[int]
    finish_reason: FinishReason
    metrics: RequestMetrics
    text: str | None = None
    error: str | None = None

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "output_token_ids": list(self.output_token_ids),
            "finish_reason": self.finish_reason.value,
            "text": self.text,
            "error": self.error,
            **self.metrics.to_dict(),
        }
