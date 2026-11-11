"""Device selection and synchronisation helpers.

The single rule that makes Mac and CUDA code coexist: all device probing is
lazy.  ``torch.cuda.is_available()`` is cheap and safe to call on a Mac, but we
never import ``triton`` or build CUDA extensions at import time.
"""

from __future__ import annotations

import platform
from typing import Any

import torch

SUPPORTED_DEVICE_TYPES = ("cpu", "mps", "cuda")


def _cuda_count() -> int:
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def resolve_device(spec: str | torch.device | None = None) -> torch.device:
    """Resolve ``"auto"``/``None`` to a concrete device.

    Preference order is CUDA > MPS > CPU.  A concrete device string is validated
    against the current machine so that a Mac user asking for ``cuda`` gets an
    immediate, actionable error instead of a confusing failure during allocation.
    """
    if spec is None or str(spec) == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", 0)
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(spec)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "device 'cuda' was requested but torch.cuda.is_available() is False; "
                "run this on the GPU host (see scripts/bootstrap_autodl.sh) or pass --device cpu"
            )
        if device.index is not None and device.index >= _cuda_count():
            raise RuntimeError(f"cuda:{device.index} requested but only {_cuda_count()} device(s) visible")
    elif device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("device 'mps' requested but torch.backends.mps.is_available() is False")
    elif device.type not in SUPPORTED_DEVICE_TYPES:
        raise ValueError(f"unsupported device {spec!r}; expected one of {SUPPORTED_DEVICE_TYPES}")
    return device


def synchronize(device: torch.device | str) -> None:
    """Block until queued work on ``device`` is finished (no-op on CPU)."""
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def supports_bfloat16(device: torch.device | str) -> bool:
    device = torch.device(device)
    if device.type == "cuda":
        return torch.cuda.is_bf16_supported()
    if device.type == "mps":
        return True
    return True  # CPU bf16 is slow but numerically supported


def device_name(device: torch.device | str) -> str:
    """Human readable device description used in result metadata."""
    device = torch.device(device)
    if device.type == "cuda":
        index = device.index or 0
        return torch.cuda.get_device_name(index)
    if device.type == "mps":
        return f"Apple {platform.machine()} MPS"
    return platform.processor() or platform.machine() or "cpu"


def device_fingerprint(device: torch.device | str) -> dict[str, Any]:
    """Machine-readable device description; the basis of ``environment.json``."""
    device = torch.device(device)
    info: dict[str, Any] = {
        "device_type": device.type,
        "device_index": device.index,
        "device_name": device_name(device),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": torch.backends.mps.is_available(),
    }
    if device.type == "cuda":
        index = device.index or 0
        props = torch.cuda.get_device_properties(index)
        info.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_bytes": props.total_memory,
                "gpu_capability": f"{props.major}.{props.minor}",
                "cuda_version": torch.version.cuda,
                "cudnn_version": torch.backends.cudnn.version(),
                "torch_cuda_arch_list": torch.cuda.get_arch_list(),
            }
        )
    if device.type == "mps":
        info["mps_recommended_max_memory_bytes"] = torch.mps.recommended_max_memory()
    return info
