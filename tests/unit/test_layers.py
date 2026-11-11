"""Normalisation and MLP blocks against closed-form references."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.model.layers import MLP, RMSNorm


def test_rms_norm_matches_manual_formula() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(16, eps=1e-5)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(16))
    x = torch.randn(2, 5, 16)
    expected = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * norm.weight
    assert torch.allclose(norm(x), expected, rtol=1e-6, atol=1e-6)


def test_rms_norm_is_scale_invariant_before_weight() -> None:
    norm = RMSNorm(8)
    x = torch.randn(3, 8)
    scaled = x * 7.0
    assert torch.allclose(norm(x), norm(scaled), rtol=1e-5, atol=1e-6)


def test_rms_norm_rejects_wrong_width_and_bad_eps() -> None:
    norm = RMSNorm(8)
    with pytest.raises(ValueError, match="last dim"):
        norm(torch.randn(1, 4))
    with pytest.raises(ValueError, match="eps"):
        RMSNorm(8, eps=0.0)


def test_rms_norm_preserves_bfloat16() -> None:
    norm = RMSNorm(8)
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    out = norm(x)
    assert out.dtype is torch.bfloat16
    # The reduction happens in float32, so bf16 output must stay close to fp32.
    reference = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).bfloat16()
    assert torch.allclose(out, reference, rtol=1e-2, atol=1e-2)


def test_mlp_swiglu_matches_manual_computation() -> None:
    mlp = MLP(8, 16, hidden_act="silu")
    x = torch.randn(2, 3, 8)
    expected = mlp.down_proj(torch.nn.functional.silu(mlp.gate_proj(x)) * mlp.up_proj(x))
    assert torch.allclose(mlp(x), expected)


def test_mlp_shape_and_activation_switch() -> None:
    mlp = MLP(8, 12, hidden_act="gelu_new")
    assert mlp(torch.randn(4, 8)).shape == (4, 8)
    with pytest.raises(ValueError, match="activation"):
        MLP(8, 12, hidden_act="nope")


def test_mlp_bias_flag() -> None:
    assert MLP(8, 16, bias=True).gate_proj.bias is not None
    assert MLP(8, 16, bias=False).gate_proj.bias is None
