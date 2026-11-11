"""Device, seed, timing and statistics helpers.

Nothing in this package may import CUDA or Triton at module import time: the Mac
CPU/MPS environment must be able to import every module of ``mini_llm_infra``.
"""

from mini_llm_infra.utils.device import (
    device_name,
    resolve_device,
    supports_bfloat16,
    synchronize,
)
from mini_llm_infra.utils.seed import make_generator, set_seed
from mini_llm_infra.utils.stats import summarize
from mini_llm_infra.utils.timing import Timer, measure_cuda_events, time_callable

__all__ = [
    "Timer",
    "device_name",
    "make_generator",
    "measure_cuda_events",
    "resolve_device",
    "set_seed",
    "summarize",
    "supports_bfloat16",
    "synchronize",
    "time_callable",
]
