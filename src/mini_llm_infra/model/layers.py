"""Basic transformer building blocks: normalisation and the MLP.

All modules are dtype-preserving: they accept any floating dtype and return it,
performing reductions in float32 where that materially improves stability (RMSNorm).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

_ACTIVATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "silu": F.silu,
    "gelu": F.gelu,
    "gelu_new": lambda x: F.gelu(x, approximate="tanh"),
    "relu": F.relu,
}


class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no mean subtraction, no bias).

    Args:
        hidden_size: normalised dimension.
        eps: numerical epsilon added inside the square root.
        elementwise_affine: whether to learn a per-channel scale.

    Shape: ``[..., hidden_size]`` -> ``[..., hidden_size]``.

    The reduction runs in float32 and the result is cast back to the input dtype,
    so fp16/bfloat16 models keep a stable variance estimate.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        elementwise_affine: bool = True,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError(f"hidden_size must be positive, got {hidden_size}")
        if eps <= 0:
            raise ValueError(f"eps must be positive, got {eps}")
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = (
            nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype)) if elementwise_affine else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"RMSNorm expects last dim {self.hidden_size}, got {x.shape[-1]}")
        dtype = x.dtype
        variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps).to(dtype)
        if self.weight is not None:
            x = x * self.weight.to(dtype)
        return x

    def extra_repr(self) -> str:
        return f"{self.hidden_size}, eps={self.eps}"


class MLP(nn.Module):
    """Gated feed-forward (SwiGLU by default, Qwen2/Llama style).

    ``down(act(gate(x)) * up(x))`` with shapes::

        x:    [batch, seq, hidden]
        gate/up: [batch, seq, intermediate]
        out:  [batch, seq, hidden]
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        hidden_act: str = "silu",
        bias: bool = False,
    ) -> None:
        super().__init__()
        if hidden_act not in _ACTIVATIONS:
            raise ValueError(f"unsupported activation {hidden_act!r}; expected {sorted(_ACTIVATIONS)}")
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(_ACTIVATIONS[self.hidden_act](self.gate_proj(x)) * self.up_proj(x))


def num_parameters(module: nn.Module) -> int:
    """Total element count of all parameters (including tied ones once)."""
    seen: set[int] = set()
    total = 0
    for param in module.parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        total += param.numel()
    return total
