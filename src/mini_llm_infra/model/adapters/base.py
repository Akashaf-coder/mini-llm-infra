"""Adapter interface between Hugging Face checkpoints and this engine.

The adapter owns three things and nothing else:

1. **Configuration translation** -- HF config -> :class:`ModelConfig`.
2. **Weight mapping** -- a single, testable rename table (no string surgery
   scattered through the model code).
3. **Load verification** -- missing / unexpected / shape-mismatched tensors are
   reported, and by default *raise*.  A silently half-loaded model is the most
   expensive bug in this whole project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch

from mini_llm_infra.config import ModelConfig
from mini_llm_infra.model.transformer import CausalLMModel


@dataclass
class LoadReport:
    """Outcome of a weight load.

    Attributes:
        loaded: engine-side parameter names that were filled.
        missing: engine-side parameters the checkpoint did not provide.
        unexpected: checkpoint keys with no engine counterpart.
        shape_mismatch: ``(name, checkpoint_shape, engine_shape)`` triples.
    """

    loaded: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    unexpected: list[str] = field(default_factory=list)
    shape_mismatch: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.unexpected or self.shape_mismatch)

    def summary(self) -> str:
        return (
            f"loaded={len(self.loaded)} missing={len(self.missing)} "
            f"unexpected={len(self.unexpected)} shape_mismatch={len(self.shape_mismatch)}"
        )

    def raise_if_failed(self) -> None:
        """Raise with a full, actionable report when the load was not clean."""
        if self.ok:
            return
        problems = []
        if self.missing:
            problems.append(f"missing keys ({len(self.missing)}): {self.missing[:8]}")
        if self.unexpected:
            problems.append(f"unexpected keys ({len(self.unexpected)}): {self.unexpected[:8]}")
        if self.shape_mismatch:
            preview = [
                f"{name}: checkpoint {ckpt} vs engine {engine}"
                for name, ckpt, engine in self.shape_mismatch[:8]
            ]
            problems.append(f"shape mismatches ({len(self.shape_mismatch)}): {preview}")
        raise RuntimeError("weight load failed: " + "; ".join(problems))


@runtime_checkable
class ModelAdapter(Protocol):
    """Translation layer for one HF architecture."""

    architecture: str

    def config_from_hf(self, hf_config: Any) -> ModelConfig:
        """Build the engine config from an HF config object."""

    def build_model(self, config: ModelConfig, **kwargs: Any) -> CausalLMModel:
        """Instantiate the engine model for this architecture."""

    def map_weight_name(self, hf_name: str) -> str | None:
        """Engine parameter name for an HF tensor, or ``None`` to skip it."""

    def load_weights(self, model: CausalLMModel, state_dict: dict[str, torch.Tensor]) -> LoadReport:
        """Copy HF tensors into ``model`` and verify the result."""

    def to_hf_state_dict(self, model: CausalLMModel) -> dict[str, torch.Tensor]:
        """Reverse mapping, used to run the HF reference on identical weights."""

    def tokenizer(self, model_path: str) -> Any:
        """Load the matching tokenizer."""
