"""Qwen2 adapter (0.5B class first).

Weight layout of ``Qwen2ForCausalLM``::

    model.embed_tokens.weight
    model.layers.{i}.self_attn.{q,k,v,o}_proj.{weight,bias}
    model.layers.{i}.mlp.{gate,up,down}_proj.weight
    model.layers.{i}.input_layernorm.weight
    model.layers.{i}.post_attention_layernorm.weight
    model.norm.weight
    lm_head.weight                      (absent when embeddings are tied)

The engine uses the same names without the ``model.`` prefix, so the mapping is a
prefix strip plus a skip for ``rotary_emb.*`` (RoPE tables are recomputed, not
stored).  Note that Qwen2 uses ``q_proj`` with a **bias** while ``o_proj`` and the
MLP have none -- the adapter reads those flags from the HF config instead of
hard-coding them.

Downloading checkpoints requires network access and a token only for gated
repositories; ``scripts/download_model.py`` handles that with ``HF_TOKEN``.
"""

from __future__ import annotations

from typing import Any

import torch

from mini_llm_infra.config import ModelConfig
from mini_llm_infra.model.adapters.base import LoadReport
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.utils.logging import get_logger

logger = get_logger("adapters.qwen2")

# Keys that exist in the checkpoint but are derived, not loaded.
_SKIP_PREFIXES = ("model.rotary_emb.",)
_SKIP_SUFFIXES = (".rotary_emb.inv_freq",)


class Qwen2Adapter:
    """Adapter for ``Qwen2ForCausalLM`` checkpoints."""

    architecture = "Qwen2ForCausalLM"
    supported_architectures = ("Qwen2ForCausalLM",)

    # -- configuration ----------------------------------------------------
    @staticmethod
    def _rope_theta(hf_config: Any) -> float:
        """RoPE base frequency.

        Newer HF configs moved ``rope_theta`` into ``rope_scaling`` as
        ``{"rope_theta": 1e6, "rope_type": "default"}`` (Qwen2-0.5B ships this
        form).  Reading only the top-level attribute silently falls back to 1e4
        and produces plausible-but-wrong logits, so both forms are checked.
        """
        direct = getattr(hf_config, "rope_theta", None)
        if direct is not None:
            return float(direct)
        scaling = getattr(hf_config, "rope_scaling", None) or {}
        if isinstance(scaling, dict) and scaling.get("rope_theta") is not None:
            return float(scaling["rope_theta"])
        return 10000.0

    def config_from_hf(self, hf_config: Any) -> ModelConfig:
        """Translate a ``transformers.Qwen2Config`` into a :class:`ModelConfig`."""
        head_dim = getattr(hf_config, "head_dim", None)
        if head_dim is None:
            if hf_config.hidden_size % hf_config.num_attention_heads != 0:
                raise ValueError(
                    "hidden_size is not divisible by num_attention_heads and no explicit "
                    f"head_dim is present: {hf_config.hidden_size} vs {hf_config.num_attention_heads}"
                )
            head_dim = hf_config.hidden_size // hf_config.num_attention_heads
        return ModelConfig(
            vocab_size=hf_config.vocab_size,
            hidden_size=hf_config.hidden_size,
            num_layers=hf_config.num_hidden_layers,
            num_attention_heads=hf_config.num_attention_heads,
            num_kv_heads=getattr(hf_config, "num_key_value_heads", hf_config.num_attention_heads),
            head_dim=head_dim,
            intermediate_size=hf_config.intermediate_size,
            max_position_embeddings=hf_config.max_position_embeddings,
            rope_theta=self._rope_theta(hf_config),
            rms_norm_eps=float(getattr(hf_config, "rms_norm_eps", 1e-6)),
            tie_word_embeddings=bool(getattr(hf_config, "tie_word_embeddings", False)),
            attention_bias=bool(getattr(hf_config, "attention_bias", True)),
            o_proj_bias=False,
            mlp_bias=bool(getattr(hf_config, "mlp_bias", False)),
            hidden_act=str(getattr(hf_config, "hidden_act", "silu")),
        )

    def build_model(self, config: ModelConfig, **kwargs: Any) -> CausalLMModel:
        """Instantiate the engine model (same shapes, same names)."""
        return CausalLMModel(config, **kwargs)

    def tokenizer(self, model_path: str) -> Any:
        from transformers import AutoTokenizer  # noqa: PLC0415 - optional dependency

        return AutoTokenizer.from_pretrained(model_path)

    # -- weight mapping ---------------------------------------------------
    def map_weight_name(self, hf_name: str) -> str | None:
        """``model.layers.0.self_attn.q_proj.weight`` -> ``layers.0.self_attn.q_proj.weight``."""
        for prefix in _SKIP_PREFIXES:
            if hf_name.startswith(prefix):
                return None
        for suffix in _SKIP_SUFFIXES:
            if hf_name.endswith(suffix):
                return None
        if hf_name.startswith("model."):
            return hf_name[len("model.") :]
        if hf_name.startswith("lm_head."):
            return hf_name
        return hf_name

    def _engine_to_hf(self, engine_name: str) -> str:
        if engine_name.startswith("layers.") or engine_name in (
            "embed_tokens.weight",
            "norm.weight",
        ):
            return f"model.{engine_name}"
        return engine_name

    # -- loading ----------------------------------------------------------
    def load_weights(
        self,
        model: CausalLMModel,
        state_dict: dict[str, torch.Tensor],
        *,
        verify: bool = True,
    ) -> LoadReport:
        """Copy checkpoint tensors into ``model`` with full verification.

        Args:
            model: freshly built engine model.
            state_dict: HF-format tensors (already loaded from safetensors).
            verify: when ``True`` (default), raise on any missing/unexpected/shape
                mismatch.  Set ``False`` only in tests that inspect the report.

        Raises:
            RuntimeError: if ``verify`` and the load was not clean.
        """
        report = LoadReport()
        engine_params = dict(model.named_parameters())
        pending: dict[str, torch.Tensor] = {}

        for hf_name, tensor in state_dict.items():
            engine_name = self.map_weight_name(hf_name)
            if engine_name is None:
                continue
            if engine_name not in engine_params:
                report.unexpected.append(hf_name)
                continue
            engine_shape = tuple(engine_params[engine_name].shape)
            if tuple(tensor.shape) != engine_shape:
                report.shape_mismatch.append((hf_name, tuple(tensor.shape), engine_shape))
                continue
            pending[engine_name] = tensor
            report.loaded.append(engine_name)

        with torch.no_grad():
            for name, tensor in pending.items():
                target = engine_params[name]
                target.copy_(tensor.to(device=target.device, dtype=target.dtype))

        loaded = set(report.loaded)
        for name in engine_params:
            if name in loaded:
                continue
            if model.config.tie_word_embeddings and name == "lm_head.weight":
                continue  # aliases embed_tokens
            report.missing.append(name)

        logger.debug("qwen2 load: %s", report.summary())
        if verify:
            report.raise_if_failed()
        return report

    def to_hf_state_dict(self, model: CausalLMModel) -> dict[str, torch.Tensor]:
        """Reverse mapping so the HF reference can run the exact same weights."""
        state: dict[str, torch.Tensor] = {}
        seen: set[str] = set()
        for name, param in model.named_parameters():
            hf_name = self._engine_to_hf(name)
            if hf_name in seen:
                continue
            seen.add(hf_name)
            state[hf_name] = param.detach().cpu().clone()
        if not model.config.tie_word_embeddings and "lm_head.weight" not in state:
            state["lm_head.weight"] = model.lm_head.weight.detach().cpu().clone()
        return state


def load_checkpoint(
    model_path: str,
    *,
    device: str = "cpu",
    dtype: torch.dtype | None = None,
    attention_backend: str = "eager",
    fused_add_rmsnorm: bool = False,
):
    """Load a local Qwen2 checkpoint into an engine model.

    Returns ``(model, adapter, tokenizer)``.
    """
    from safetensors.torch import load_file  # noqa: PLC0415 - optional dependency
    from transformers import AutoConfig  # noqa: PLC0415

    adapter = Qwen2Adapter()
    hf_config = AutoConfig.from_pretrained(model_path)
    if hf_config.architectures and hf_config.architectures[0] not in adapter.supported_architectures:
        raise ValueError(
            f"{model_path} is {hf_config.architectures[0]}, this adapter supports "
            f"{adapter.supported_architectures}"
        )
    config = adapter.config_from_hf(hf_config)
    if fused_add_rmsnorm:
        config = config.replace(fused_add_rmsnorm=True)
    model = adapter.build_model(config, device=device, dtype=dtype, attention_backend=attention_backend)

    import json
    from pathlib import Path

    index_path = Path(model_path) / "model.safetensors.index.json"
    state: dict[str, torch.Tensor] = {}
    if index_path.exists():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        for filename in sorted(set(weight_map.values())):
            state.update(load_file(str(Path(model_path) / filename)))
    else:
        files = sorted(Path(model_path).glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no safetensors weights found in {model_path}")
        for file in files:
            state.update(load_file(str(file)))

    adapter.load_weights(model, state)
    tokenizer = None
    try:
        tokenizer = adapter.tokenizer(model_path)
    except Exception as exc:  # tokenizer files may be absent in trimmed checkpoints
        logger.warning("tokenizer could not be loaded for %s: %s", model_path, exc)
    return model, adapter, tokenizer
