"""Model execution wrapper.

``ModelRunner`` is the only component that calls the transformer.  It keeps the
engine free of tensor-shape knowledge and gives benchmarks a single seam to
instrument (``runner.execute``).
"""

from __future__ import annotations

import torch

from mini_llm_infra.cache.base import KVCache
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.runner.input_builder import ModelInput
from mini_llm_infra.utils.device import synchronize


class ModelRunner:
    """Runs prefill and decode forwards and returns per-request logits.

    Args:
        model: the transformer.
        cache: KV cache attached to every forward, or ``None`` for the
            no-cache reference path (used to prove cache correctness).
        logits_dtype: dtype of the returned logits (float32 by default, because
            sampling in fp16 loses precision on near-ties).
    """

    def __init__(
        self,
        model: CausalLMModel,
        cache: KVCache | None = None,
        *,
        logits_dtype: torch.dtype = torch.float32,
    ) -> None:
        self.model = model
        self.cache = cache
        self.logits_dtype = logits_dtype

    @torch.inference_mode()
    def execute(self, batch: ModelInput) -> torch.Tensor:
        """Single forward pass; returns ``[batch, vocab_size]`` logits."""
        logits = self.model.forward(
            batch.input_ids,
            batch.positions,
            cache=self.cache,
            metadata=batch.metadata,
            logit_indices=batch.metadata.logit_indices,
        )
        if logits.dtype != self.logits_dtype:
            logits = logits.to(self.logits_dtype)
        return logits

    @torch.inference_mode()
    def prefill(self, batch: ModelInput) -> torch.Tensor:
        """Prefill a batch of prompts (``batch.metadata.phase == "prefill"``)."""
        if batch.metadata.phase != "prefill":
            raise ValueError(f"expected a prefill batch, got phase={batch.metadata.phase!r}")
        return self.execute(batch)

    @torch.inference_mode()
    def decode(self, batch: ModelInput) -> torch.Tensor:
        """Decode one token per request (``batch.metadata.phase == "decode"``)."""
        if batch.metadata.phase != "decode":
            raise ValueError(f"expected a decode batch, got phase={batch.metadata.phase!r}")
        return self.execute(batch)

    def synchronize(self) -> None:
        """Wait for device work; used around timing boundaries."""
        synchronize(self.model.device)

    def memory_bytes(self) -> int | None:
        """Bytes held by the KV cache, or ``None`` without a cache."""
        return self.cache.memory_bytes() if self.cache is not None else None
