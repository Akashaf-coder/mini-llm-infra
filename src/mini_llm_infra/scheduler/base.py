"""Scheduler interfaces and batch plans.

A scheduler's only job is to answer, once per step: *which requests run, in which
phase, and which physical slots do their new tokens use?*  It never touches model
weights or tensors beyond slot ids.

The output is split into two plans (prefill and decode) because the engine runs
one forward pass per plan: mixing phases inside a single padded batch would force
one phase to pay the other's shape.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Literal

import torch

from mini_llm_infra.request import Request

Phase = Literal["prefill", "decode"]
BatchingMode = Literal["serial", "static", "continuous"]


@dataclass
class BatchPlan:
    """One forward pass worth of work.

    Attributes:
        phase: ``"prefill"`` or ``"decode"``.
        requests: requests in row order.
        slot_mapping: ``[sum(q_lens)]`` physical slots for the K/V written by this
            pass, row-major.
        q_lens: ``[batch]`` query tokens per row (prompt length, or 1 for decode).
        kv_lens: ``[batch]`` total cached tokens after this pass.
        block_tables: ``[batch, max_blocks]`` or ``None`` for the contiguous cache.
        token_starts: for a chunked prefill, the inclusive prompt offset where each
            row's query chunk starts.  ``None`` means every row starts at 0 (the
            original full-prompt behaviour).
    """

    phase: Phase
    requests: list[Request]
    slot_mapping: torch.Tensor
    q_lens: torch.Tensor
    kv_lens: torch.Tensor
    block_tables: torch.Tensor | None = None
    token_starts: list[int] | None = None

    def __post_init__(self) -> None:
        if not self.requests:
            raise ValueError("a BatchPlan must contain at least one request")
        batch = len(self.requests)
        if self.q_lens.shape != (batch,) or self.kv_lens.shape != (batch,):
            raise ValueError(
                f"q_lens/kv_lens must be [{batch}], got {tuple(self.q_lens.shape)} / "
                f"{tuple(self.kv_lens.shape)}"
            )
        if self.slot_mapping.numel() != int(self.q_lens.sum()):
            raise ValueError(
                f"slot_mapping has {self.slot_mapping.numel()} entries but sum(q_lens)="
                f"{int(self.q_lens.sum())}"
            )
        if self.block_tables is not None and self.block_tables.shape[0] != batch:
            raise ValueError(f"block_tables has {self.block_tables.shape[0]} rows but batch is {batch}")
        if self.token_starts is not None and len(self.token_starts) != batch:
            raise ValueError(f"token_starts must have {batch} entries, got {len(self.token_starts)}")

    @property
    def batch_size(self) -> int:
        return len(self.requests)

    @property
    def num_tokens(self) -> int:
        return int(self.q_lens.sum())

    @property
    def max_q_len(self) -> int:
        return int(self.q_lens.max())

    @property
    def max_kv_len(self) -> int:
        return int(self.kv_lens.max())

    @property
    def request_ids(self) -> list[str]:
        return [request.request_id for request in self.requests]

    def __repr__(self) -> str:
        return (
            f"BatchPlan(phase={self.phase}, batch={self.batch_size}, "
            f"tokens={self.num_tokens}, max_q_len={self.max_q_len})"
        )


@dataclass
class SchedulerOutput:
    """Result of one :meth:`BaseScheduler.schedule` call."""

    step_index: int
    prefill: BatchPlan | None
    decode: BatchPlan | None
    num_scheduled_tokens: int
    num_waiting: int
    num_running: int
    num_free_blocks: int
    schedule_ms: float
    num_stalled: int = 0
    stats: dict[str, int] = field(default_factory=dict)

    @property
    def prefill_requests(self) -> list[Request]:
        return self.prefill.requests if self.prefill else []

    @property
    def decode_requests(self) -> list[Request]:
        return self.decode.requests if self.decode else []

    @property
    def is_empty(self) -> bool:
        return self.prefill is None and self.decode is None


class BaseScheduler(ABC):
    """Admission control and per-step batch formation."""

    @abstractmethod
    def add_request(self, request: Request) -> None:
        """Put a request in the waiting queue."""

    @abstractmethod
    def schedule(self, now: float = 0.0) -> SchedulerOutput:
        """Choose the requests (and slots) for the next step."""

    @abstractmethod
    def finish_request(self, request: Request, now: float = 0.0) -> None:
        """Release a completed request's resources."""

    @abstractmethod
    def abort_request(self, request_id: str, now: float = 0.0) -> bool:
        """Drop a waiting/running request; returns ``True`` if found."""

    @property
    @abstractmethod
    def num_waiting(self) -> int: ...

    @property
    @abstractmethod
    def num_running(self) -> int: ...

    @property
    @abstractmethod
    def num_free_blocks(self) -> int: ...
