"""Attention backend registry.

Only ``eager`` and ``sdpa`` are always importable.  ``triton`` is imported
lazily so that a Mac without Triton can still import this package, and asking
for it produces an actionable error instead of an ImportError at import time.
"""

from __future__ import annotations

import torch

from mini_llm_infra.kernels.base import AttentionBackend, repeat_kv
from mini_llm_infra.kernels.eager_attention import EagerAttentionBackend
from mini_llm_infra.kernels.sdpa_attention import SDPAAttentionBackend, active_sdpa_backend

BACKEND_NAMES = ("eager", "sdpa", "triton", "triton_paged")


def build_attention_backend(name: str) -> AttentionBackend:
    """Instantiate an attention backend by name.

    Args:
        name: one of ``BACKEND_NAMES``.

    Raises:
        ValueError: for an unknown name.
        RuntimeError: for ``triton`` on a host where Triton/CUDA is unavailable.
    """
    key = name.lower()
    if key == "eager":
        return EagerAttentionBackend()
    if key == "sdpa":
        return SDPAAttentionBackend()
    if key == "triton":
        from mini_llm_infra.kernels.triton_attention import (  # noqa: PLC0415
            HAS_TRITON,
            TRITON_IMPORT_ERROR,
            TritonAttentionBackend,
        )

        if not HAS_TRITON:
            raise RuntimeError(
                f"attention backend 'triton' requires Triton (import error: {TRITON_IMPORT_ERROR}); "
                "Triton has no macOS build -- run this on the CUDA host or use 'eager'/'sdpa'"
            )
        if not torch.cuda.is_available():
            raise RuntimeError("attention backend 'triton' requires a CUDA device; none is visible here")
        return TritonAttentionBackend()
    if key == "triton_paged":
        from mini_llm_infra.kernels.triton_paged_attention import (  # noqa: PLC0415
            HAS_TRITON,
            TRITON_IMPORT_ERROR,
            TritonPagedAttentionBackend,
        )

        if not HAS_TRITON:
            raise RuntimeError(
                "attention backend 'triton_paged' requires Triton "
                f"(import error: {TRITON_IMPORT_ERROR}); run it on a CUDA host"
            )
        if not torch.cuda.is_available():
            raise RuntimeError(
                "attention backend 'triton_paged' requires a CUDA device; none is visible here"
            )
        return TritonPagedAttentionBackend()
    raise ValueError(f"unknown attention backend {name!r}; expected one of {BACKEND_NAMES}")


__all__ = [
    "BACKEND_NAMES",
    "AttentionBackend",
    "EagerAttentionBackend",
    "SDPAAttentionBackend",
    "active_sdpa_backend",
    "build_attention_backend",
    "repeat_kv",
]
