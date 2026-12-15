"""Batch assembly: scheduler plans -> padded tensors + metadata.

The builder is the only place that knows about padding.  It converts a
:class:`~mini_llm_infra.scheduler.base.BatchPlan` (row-major real tokens plus slot
ids) into the padded tensors the transformer eats, and produces the two index
tensors that make padding harmless:

* ``token_indices`` -- which padded positions are real (used by the cache write),
* ``logit_indices`` -- which position holds each row's prediction.

Right-padding is used so that RoPE positions stay ``0..q_len-1`` for every row.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mini_llm_infra.model.metadata import AttentionMetadata
from mini_llm_infra.scheduler.base import BatchPlan


@dataclass
class ModelInput:
    """Everything one forward pass needs.

    Attributes:
        input_ids: ``[batch, seq]`` ``torch.long``; padded positions hold
            ``pad_token_id`` and are ignored via ``metadata``.
        positions: ``[batch, seq]`` ``torch.long`` absolute RoPE positions.
        metadata: batch geometry consumed by attention and the cache.
        request_ids: ``[batch]`` ids in row order.
    """

    input_ids: torch.Tensor
    positions: torch.Tensor
    metadata: AttentionMetadata
    request_ids: list[str]

    @property
    def batch_size(self) -> int:
        return self.input_ids.shape[0]

    @property
    def seq_len(self) -> int:
        return self.input_ids.shape[1]


class InputBuilder:
    """Turn a :class:`BatchPlan` into a :class:`ModelInput`.

    Args:
        pad_token_id: filler id for padded positions (never attended, never cached).
        device: tensor device.
    """

    def __init__(self, pad_token_id: int = 0, device: torch.device | str = "cpu") -> None:
        if pad_token_id < 0:
            raise ValueError(f"pad_token_id must be non-negative, got {pad_token_id}")
        self.pad_token_id = pad_token_id
        self.device = torch.device(device)

    def build(self, plan: BatchPlan) -> ModelInput:
        if not plan.requests:
            raise ValueError("cannot build a ModelInput from an empty plan")
        if plan.phase == "prefill":
            return self._build_prefill(plan)
        return self._build_decode(plan)

    def _build_prefill(self, plan: BatchPlan) -> ModelInput:
        batch = plan.batch_size
        q_len = plan.max_q_len
        input_ids = torch.full((batch, q_len), self.pad_token_id, dtype=torch.long, device=self.device)
        positions = torch.zeros((batch, q_len), dtype=torch.long, device=self.device)
        token_index_list: list[int] = []
        logit_indices = torch.empty(batch, dtype=torch.long, device=self.device)

        for row, request in enumerate(plan.requests):
            length = int(plan.q_lens[row])
            start = int(plan.token_starts[row]) if plan.token_starts is not None else 0
            if length > q_len:
                raise ValueError(
                    f"request {request.request_id!r} chunk length {length} exceeds plan width {q_len}"
                )
            if start + length > request.num_prompt_tokens:
                raise ValueError(
                    f"request {request.request_id!r} prefill chunk [{start}, {start + length}) "
                    f"exceeds prompt length {request.num_prompt_tokens}"
                )
            input_ids[row, :length] = torch.tensor(
                request.prompt_token_ids[start : start + length], dtype=torch.long
            )
            positions[row, :length] = torch.arange(start, start + length, dtype=torch.long)
            token_index_list.extend(range(row * q_len, row * q_len + length))
            logit_indices[row] = row * q_len + length - 1

        token_indices = torch.tensor(token_index_list, dtype=torch.long, device=self.device)
        metadata = AttentionMetadata(
            phase="prefill",
            q_lens=plan.q_lens.to(self.device),
            kv_lens=plan.kv_lens.to(self.device),
            slot_mapping=plan.slot_mapping.to(self.device),
            token_indices=token_indices,
            block_tables=plan.block_tables.to(self.device) if plan.block_tables is not None else None,
            logit_indices=logit_indices,
            needs_token_select=True,
        )
        return ModelInput(
            input_ids=input_ids,
            positions=positions,
            metadata=metadata,
            request_ids=plan.request_ids,
        )

    def _build_decode(self, plan: BatchPlan) -> ModelInput:
        batch = plan.batch_size
        input_ids = torch.empty((batch, 1), dtype=torch.long, device=self.device)
        positions = torch.empty((batch, 1), dtype=torch.long, device=self.device)
        for row, request in enumerate(plan.requests):
            if request.num_prompt_tokens + request.num_output_tokens != int(plan.kv_lens[row]):
                raise ValueError(
                    f"request {request.request_id!r}: prompt+output tokens "
                    f"({request.num_prompt_tokens + request.num_output_tokens}) disagrees with "
                    f"reserved kv length {int(plan.kv_lens[row])}"
                )
            input_ids[row, 0] = request.last_token_id()
            positions[row, 0] = int(plan.kv_lens[row]) - 1

        metadata = AttentionMetadata(
            phase="decode",
            q_lens=plan.q_lens.to(self.device),
            kv_lens=plan.kv_lens.to(self.device),
            slot_mapping=plan.slot_mapping.to(self.device),
            token_indices=torch.arange(batch, dtype=torch.long, device=self.device),
            block_tables=plan.block_tables.to(self.device) if plan.block_tables is not None else None,
            logit_indices=torch.arange(batch, dtype=torch.long, device=self.device),
            needs_token_select=False,
        )
        return ModelInput(
            input_ids=input_ids,
            positions=positions,
            metadata=metadata,
            request_ids=plan.request_ids,
        )
