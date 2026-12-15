"""Token sampling.

The sampler is a pure function of ``logits`` + per-request parameters + a
per-request generator.  It holds no cross-request state, which is what makes
seeded sampling reproducible even when batch composition changes between steps.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from mini_llm_infra.request import SamplingParams


def apply_top_k(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    """Zero-out (as ``-inf``) all but the ``top_k`` highest logits per row."""
    if top_k is None or top_k >= logits.shape[-1]:
        return logits
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    kth = torch.topk(logits, top_k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def apply_top_p(logits: torch.Tensor, top_p: float | None) -> torch.Tensor:
    """Nucleus filtering: keep the smallest prefix whose cumulative prob >= top_p."""
    if top_p is None or top_p >= 1.0:
        return logits
    if not 0.0 < top_p <= 1.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
    # Always keep the most likely token, even if its own probability exceeds top_p.
    keep = cumulative - torch.softmax(sorted_logits, dim=-1) < top_p
    keep[..., 0] = True
    sorted_logits = sorted_logits.masked_fill(~keep, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, sorted_logits)


class Sampler:
    """Greedy and stochastic decoding for a batch of rows."""

    def __init__(self, *, greedy_tolerance: float = 0.0) -> None:
        if greedy_tolerance < 0:
            raise ValueError("greedy_tolerance must be >= 0")
        self.greedy_tolerance = greedy_tolerance

    def sample(
        self,
        logits: torch.Tensor,
        params: Sequence[SamplingParams],
        generators: Sequence[torch.Generator | None] | None = None,
    ) -> list[int]:
        """Pick one token per row.

        Args:
            logits: ``[batch, vocab_size]`` float tensor (any device).
            params: one :class:`SamplingParams` per row.
            generators: optional per-row generators (required for stochastic rows).

        Returns:
            ``list[int]`` of length ``batch``.
        """
        if logits.dim() != 2:
            raise ValueError(f"logits must be [batch, vocab], got {tuple(logits.shape)}")
        batch = logits.shape[0]
        if len(params) != batch:
            raise ValueError(f"got {len(params)} sampling params for batch {batch}")
        if generators is not None and len(generators) != batch:
            raise ValueError(f"got {len(generators)} generators for batch {batch}")

        working = logits.float() if logits.dtype != torch.float32 else logits
        if all(param.is_greedy for param in params):
            # One device-to-host copy for the whole batch.  The per-row loop below
            # calls ``.item()`` once per request, which is one CUDA synchronisation
            # per request per decode step -- a measurable cost at batch 8.
            return [int(token) for token in torch.argmax(working, dim=-1).tolist()]

        tokens: list[int] = []
        for row, param in enumerate(params):
            row_logits = working[row]
            if param.is_greedy:
                tokens.append(int(torch.argmax(row_logits).item()))
                continue
            generator = None if generators is None else generators[row]
            if generator is None:
                raise ValueError(
                    f"stochastic sampling for request with temperature={param.temperature} "
                    "requires an explicit generator so runs are reproducible"
                )
            scaled = row_logits / max(param.temperature, 1e-5)
            scaled = apply_top_k(scaled, param.top_k)
            scaled = apply_top_p(scaled, param.top_p)
            probs = torch.softmax(scaled, dim=-1)
            if not torch.isfinite(probs).all() or float(probs.sum()) == 0.0:
                raise RuntimeError("sampling produced non-finite probabilities; check logits for NaN")
            token = torch.multinomial(probs.cpu(), num_samples=1, generator=generator)
            tokens.append(int(token.item()))
        return tokens


def greedy_tokens(logits: torch.Tensor) -> list[int]:
    """Argmax convenience used by tests and the no-cache reference path."""
    if logits.dim() != 2:
        raise ValueError(f"logits must be [batch, vocab], got {tuple(logits.shape)}")
    return [int(t) for t in torch.argmax(logits, dim=-1).tolist()]
