"""Real-model adapters.

Only one architecture is supported on purpose (Qwen2, 0.5B class).  Adding a
second architecture is a small, well-defined task: implement
:class:`~mini_llm_infra.model.adapters.base.ModelAdapter` and register it here.
"""

from __future__ import annotations

from typing import Any

from mini_llm_infra.model.adapters.base import LoadReport, ModelAdapter
from mini_llm_infra.model.adapters.qwen2 import Qwen2Adapter, load_checkpoint

ADAPTERS: dict[str, Any] = {
    Qwen2Adapter.architecture: Qwen2Adapter,
}


def build_adapter(architecture: str) -> ModelAdapter:
    """Return an adapter instance for ``architecture`` (e.g. ``Qwen2ForCausalLM``)."""
    key = architecture.strip()
    if key not in ADAPTERS:
        raise ValueError(f"no adapter registered for {architecture!r}; known: {sorted(ADAPTERS)}")
    return ADAPTERS[key]()


def adapter_for_config(hf_config: Any) -> ModelAdapter:
    """Pick the adapter for a loaded HF config object."""
    architectures = list(getattr(hf_config, "architectures", None) or [])
    for architecture in architectures:
        if architecture in ADAPTERS:
            return build_adapter(architecture)
    if len(architectures) == 1:
        raise ValueError(f"unsupported architecture {architectures[0]!r}; known: {sorted(ADAPTERS)}")
    raise ValueError(f"cannot infer architecture from {architectures!r}")


__all__ = [
    "ADAPTERS",
    "LoadReport",
    "ModelAdapter",
    "Qwen2Adapter",
    "adapter_for_config",
    "build_adapter",
    "load_checkpoint",
]
