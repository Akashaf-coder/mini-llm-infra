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
        if x.device.type == "cuda" and hasattr(F, "rms_norm"):
            # Fused CUDA RMSNorm: one or two kernels instead of pow/mean/rsqrt/cast
            # chains per norm.  CPU keeps the explicit float32 reference formula;
            # fp16 CUDA parity is checked within the declared 4-ulp budget (one
            # extra rounding from the fused path versus the explicit formula).
            weight = self.weight.to(dtype) if self.weight is not None else None
            return F.rms_norm(x, (self.hidden_size,), weight, self.eps)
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
        self._gate_up_cache: tuple[torch.Tensor, torch.Tensor | None] | None = None
        self._gate_up_cache_key: object | None = None

    def _fused_gate_up(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        weights = (self.gate_proj.weight, self.up_proj.weight)
        biases = (self.gate_proj.bias, self.up_proj.bias)
        key = (
            tuple(weight._version for weight in weights),
            x.device,
            x.dtype,
        )
        if self._gate_up_cache is None or self._gate_up_cache_key != key:
            with torch.no_grad():
                weight = torch.cat(weights, dim=0)
                bias = None
                if any(bias_i is not None for bias_i in biases):
                    if any(bias_i is None for bias_i in biases):
                        raise RuntimeError("gate/up projections must all have biases or none")
                    bias = torch.cat([bias_i for bias_i in biases if bias_i is not None], dim=0)
            self._gate_up_cache = (weight, bias)
            self._gate_up_cache_key = key
        return self._gate_up_cache

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight, bias = self._fused_gate_up(x)
        projected = F.linear(x, weight, bias)
        if self.hidden_act == "silu" and x.is_cuda:
            from mini_llm_infra.kernels.triton_swiglu import fused_silu_mul  # noqa: PLC0415

            fused = fused_silu_mul(projected, self.intermediate_size)
            if fused is not None:
                return self.down_proj(fused)
        gate, up = projected.chunk(2, dim=-1)
        return self.down_proj(_ACTIVATIONS[self.hidden_act](gate) * up)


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
