"""Deterministic seeding helpers.

The project forbids module-level mutable generators: every stochastic operation
receives an explicit generator.  These helpers only seed the *global* RNGs for
test setup and weight initialisation.
"""

from __future__ import annotations

import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs deterministically."""
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    random.seed(seed)
    np.random.seed(seed % (2**32))  # noqa: NPY002 - global seeding is the point here
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_generator(seed: int, device: torch.device | str = "cpu") -> torch.Generator:
    """Create an isolated generator so sampling never touches global RNG state."""
    generator = torch.Generator(device=torch.device(device))
    generator.manual_seed(seed)
    return generator
