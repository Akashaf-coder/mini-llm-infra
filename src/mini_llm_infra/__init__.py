"""mini-llm-infra: a teaching-grade single-node LLM inference engine.

The package is organised in the same order as the engineering spec:

* :mod:`mini_llm_infra.config`   -- immutable, validated configuration objects
* :mod:`mini_llm_infra.model`    -- tiny decoder-only transformer + real-model adapters
* :mod:`mini_llm_infra.cache`    -- contiguous and paged KV cache implementations
* :mod:`mini_llm_infra.scheduler`-- FCFS continuous batching
* :mod:`mini_llm_infra.runner`   -- batch assembly and model execution
* :mod:`mini_llm_infra.engine`   -- request orchestration
* :mod:`mini_llm_infra.kernels`  -- eager / SDPA / Triton attention backends
"""

from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig

__all__ = ["CacheConfig", "ModelConfig", "SchedulerConfig", "__version__"]
__version__ = "0.1.0"
