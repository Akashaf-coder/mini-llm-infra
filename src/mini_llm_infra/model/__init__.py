"""Model package: transformer blocks, RoPE and real-model adapters.

This package intentionally re-exports nothing at import time.  ``kernels.base``
depends on ``model.metadata``, and eager re-exports would create an import cycle
(``kernels`` -> ``model`` -> ``kernels``).  Import the concrete module you need::

    from mini_llm_infra.model.transformer import CausalLMModel
    from mini_llm_infra.model.adapters import build_adapter
"""
