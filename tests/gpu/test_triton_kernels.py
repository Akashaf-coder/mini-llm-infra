"""Triton exercise kernels: vector add, row softmax, tiled matmul.

All tests require a CUDA device; none of them run on the Mac.
"""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.kernels.triton_basics import HAS_TRITON, matmul, row_softmax, vector_add

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required"),
    pytest.mark.skipif(not HAS_TRITON, reason="Triton not installed"),
]


def test_vector_add_matches_torch() -> None:
    x = torch.randn(10_003, device="cuda")
    y = torch.randn(10_003, device="cuda")
    assert torch.allclose(vector_add(x, y), x + y)


def test_vector_add_handles_tail_block() -> None:
    x = torch.randn(1, device="cuda")
    y = torch.randn(1, device="cuda")
    assert torch.allclose(vector_add(x, y), x + y)


def test_vector_add_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        vector_add(torch.randn(4, device="cuda"), torch.randn(5, device="cuda"))


def test_row_softmax_matches_torch() -> None:
    x = torch.randn(37, 129, device="cuda") * 10
    expected = torch.softmax(x, dim=-1)
    assert torch.allclose(row_softmax(x), expected, rtol=1e-4, atol=1e-5)


def test_row_softmax_is_stable_for_large_values() -> None:
    x = torch.tensor([[1e4, 1e4 - 1.0, 0.0]], device="cuda")
    out = row_softmax(x)
    assert torch.isfinite(out).all()
    assert torch.allclose(out.float(), torch.softmax(x.float(), dim=-1), rtol=1e-4)


def test_row_softmax_rejects_non_2d() -> None:
    with pytest.raises(ValueError, match="2-D"):
        row_softmax(torch.randn(2, 2, 2, device="cuda"))


@pytest.mark.parametrize(("m", "n", "k"), [(64, 64, 32), (65, 33, 17), (1, 1, 1)])
def test_matmul_matches_torch(m: int, n: int, k: int) -> None:
    a = torch.randn(m, k, device="cuda", dtype=torch.float16)
    b = torch.randn(k, n, device="cuda", dtype=torch.float16)
    out = matmul(a, b)
    expected = (a.float() @ b.float()).half()
    assert torch.allclose(out.float(), expected.float(), rtol=1e-2, atol=1e-2)


def test_matmul_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="inner dims"):
        matmul(torch.randn(4, 8, device="cuda"), torch.randn(9, 4, device="cuda"))
