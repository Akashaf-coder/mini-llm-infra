"""Configuration objects.

Every configuration object in this module is immutable and validates itself at
construction time.  The rule of the project is: an invalid shape combination,
an unsupported dtype/device pair, or a zero-sized cache must fail *before* any
weights or cache memory are allocated, with a message that names the offending
field.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Literal, get_args

import torch

AttentionBackendName = Literal["eager", "sdpa", "triton", "triton_paged"]
CacheBackendName = Literal["contiguous", "paged"]
SchedulingPolicy = Literal["fcfs"]

_DEVICE_TYPES = ("cpu", "mps", "cuda", "auto")
_FLOATING_DTYPES = {
    torch.float32: "float32",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float64: "float64",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _check_positive_int(name: str, value: Any) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True)
class ModelConfig:
    """Static shape description of a decoder-only transformer.

    All layers share the same shapes.  Tensor conventions used throughout the
    project (see ``docs/architecture.md``):

    * ``input_ids``: ``[batch, seq]``, ``torch.long``
    * hidden states: ``[batch, seq, hidden_size]``
    * attention projections are reshaped to ``[batch, heads, seq, head_dim]``
    * logits: ``[batch, seq, vocab_size]``
    """

    vocab_size: int
    hidden_size: int
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    intermediate_size: int
    max_position_embeddings: int
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    attention_bias: bool = True
    o_proj_bias: bool = False
    mlp_bias: bool = False
    hidden_act: str = "silu"
    # experimental CUDA path (default off; needs GPU validation before enabling in benchmarks)
    fused_add_rmsnorm: bool = False

    def __post_init__(self) -> None:
        _check_positive_int("vocab_size", self.vocab_size)
        _check_positive_int("hidden_size", self.hidden_size)
        _check_positive_int("num_layers", self.num_layers)
        _check_positive_int("num_attention_heads", self.num_attention_heads)
        _check_positive_int("num_kv_heads", self.num_kv_heads)
        _check_positive_int("head_dim", self.head_dim)
        _check_positive_int("intermediate_size", self.intermediate_size)
        _check_positive_int("max_position_embeddings", self.max_position_embeddings)

        _require(
            self.num_attention_heads * self.head_dim == self.hidden_size,
            "hidden_size "
            f"({self.hidden_size}) must equal num_attention_heads "
            f"({self.num_attention_heads}) * head_dim ({self.head_dim})",
        )
        _require(
            self.num_attention_heads % self.num_kv_heads == 0,
            f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
            f"num_kv_heads ({self.num_kv_heads})",
        )
        _require(
            self.num_kv_heads <= self.num_attention_heads,
            "num_kv_heads must be <= num_attention_heads",
        )
        _require(self.rope_theta > 1.0, f"rope_theta must be > 1.0, got {self.rope_theta}")
        _require(self.rms_norm_eps > 0.0, f"rms_norm_eps must be > 0, got {self.rms_norm_eps}")
        _require(
            self.hidden_act in ("silu", "gelu", "gelu_new", "relu"),
            f"hidden_act must be one of silu/gelu/gelu_new/relu, got {self.hidden_act!r}",
        )

    # -- derived geometry -------------------------------------------------
    @property
    def num_kv_groups(self) -> int:
        """How many query heads share one KV head (1 for MHA, >1 for GQA)."""
        return self.num_attention_heads // self.num_kv_heads

    @property
    def attention_scale(self) -> float:
        return self.head_dim**-0.5

    def num_parameters(self, include_lm_head: bool = True) -> int:
        """Analytic parameter count; used to sanity check weight loading."""
        qkv = self.hidden_size * (
            self.num_attention_heads * self.head_dim + 2 * self.num_kv_heads * self.head_dim
        )
        qkv_bias = (
            (self.num_attention_heads + 2 * self.num_kv_heads) * self.head_dim if self.attention_bias else 0
        )
        proj = self.num_attention_heads * self.head_dim * self.hidden_size
        proj_bias = self.hidden_size if self.o_proj_bias else 0
        mlp = 3 * self.hidden_size * self.intermediate_size
        mlp_bias = 3 * self.intermediate_size if self.mlp_bias else 0
        norms = 2 * self.hidden_size
        per_layer = qkv + qkv_bias + proj + proj_bias + mlp + mlp_bias + norms
        total = self.vocab_size * self.hidden_size  # embedding
        total += self.num_layers * per_layer
        total += self.hidden_size  # final norm
        if include_lm_head and not self.tie_word_embeddings:
            total += self.vocab_size * self.hidden_size
        return total

    def cache_bytes(self, num_tokens: int, dtype: torch.dtype) -> int:
        """Bytes needed to cache ``num_tokens`` tokens across all layers (K and V)."""
        itemsize = torch.tensor([], dtype=dtype).element_size()
        return 2 * self.num_layers * num_tokens * self.num_kv_heads * self.head_dim * itemsize

    # -- (de)serialisation ------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown ModelConfig fields: {unknown}")
        return cls(**data)

    def replace(self, **overrides: Any) -> ModelConfig:
        return dataclasses.replace(self, **overrides)


@dataclass(frozen=True)
class CacheConfig:
    """Geometry of the KV cache pool.

    The *same* total token capacity (``num_blocks * block_size`` slots) is used
    by both backends so that contiguous-vs-paged experiments are apples to
    apples:

    * ``paged``: storage is a flat array of ``num_blocks * block_size`` slots;
      requests own arbitrary blocks chained through a block table.
    * ``contiguous``: storage is logically
      ``[max_num_seqs, max_seq_len]``; a request owns one contiguous region.

    ``slot`` is the physical unit of storage: one slot holds ``block_size``
    tokens for K and V in every layer.
    """

    block_size: int
    num_blocks: int
    dtype: torch.dtype = torch.float32
    backend: CacheBackendName = "paged"
    device: str = "cpu"
    max_num_seqs: int = 1
    max_seq_len: int | None = None

    def __post_init__(self) -> None:
        _check_positive_int("block_size", self.block_size)
        _check_positive_int("num_blocks", self.num_blocks)
        _check_positive_int("max_num_seqs", self.max_num_seqs)
        _require(
            self.backend in get_args(CacheBackendName),
            f"cache backend must be one of {get_args(CacheBackendName)}, got {self.backend!r}",
        )
        _require(
            isinstance(self.dtype, torch.dtype) and self.dtype in _FLOATING_DTYPES,
            f"cache dtype must be a floating torch.dtype, got {self.dtype!r}",
        )
        device_type = self.device.split(":")[0]
        _require(
            device_type in _DEVICE_TYPES,
            f"device must start with one of {_DEVICE_TYPES}, got {self.device!r}",
        )
        if device_type == "cpu" and self.dtype == torch.float16:
            raise ValueError(
                "float16 KV cache on CPU is rejected: CPU fp16 matmul is not a supported "
                "reference path. Use float32 (reference) or bfloat16."
            )
        if self.backend == "contiguous":
            if self.max_seq_len is None:
                raise ValueError("contiguous cache requires an explicit max_seq_len")
            _require(
                self.max_num_seqs * self.max_seq_len <= self.capacity_tokens,
                f"contiguous cache needs max_num_seqs*max_seq_len="
                f"{self.max_num_seqs * self.max_seq_len} slots but num_blocks*block_size="
                f"{self.capacity_tokens}",
            )
        elif self.max_seq_len is None:
            # A single request may legally fill the whole pool.
            object.__setattr__(self, "max_seq_len", self.capacity_tokens)

    @property
    def capacity_tokens(self) -> int:
        """Total number of token slots in the pool."""
        return self.num_blocks * self.block_size

    @property
    def capacity_blocks(self) -> int:
        return self.num_blocks

    def bytes_per_block(self, model: ModelConfig) -> int:
        """Bytes for one physical block across *all* layers (K and V)."""
        return model.cache_bytes(self.block_size, self.dtype)

    def total_bytes(self, model: ModelConfig) -> int:
        return model.cache_bytes(self.capacity_tokens, self.dtype)

    def to_dict(self) -> dict[str, Any]:
        data = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        data["dtype"] = _FLOATING_DTYPES[self.dtype]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CacheConfig:
        data = dict(data)
        if "dtype" in data:
            data["dtype"] = dtype_from_str(data["dtype"])
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown CacheConfig fields: {unknown}")
        return cls(**data)


@dataclass(frozen=True)
class SchedulerConfig:
    """Admission / batching limits for one scheduling step."""

    max_num_seqs: int
    max_num_batched_tokens: int
    policy: SchedulingPolicy = "fcfs"
    chunked_prefill: bool = False
    enable_preemption: bool = False
    enable_prefix_cache: bool = False
    prefix_cache_blocks: int | None = None

    def __post_init__(self) -> None:
        _check_positive_int("max_num_seqs", self.max_num_seqs)
        _check_positive_int("max_num_batched_tokens", self.max_num_batched_tokens)
        _require(
            self.policy in get_args(SchedulingPolicy),
            f"scheduler policy must be one of {get_args(SchedulingPolicy)}, got {self.policy!r}",
        )
        if self.prefix_cache_blocks is not None and self.prefix_cache_blocks < 0:
            raise ValueError(f"prefix_cache_blocks must be non-negative, got {self.prefix_cache_blocks}")

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SchedulerConfig:
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown SchedulerConfig fields: {unknown}")
        return cls(**data)


def dtype_from_str(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, torch.dtype):
        return value
    mapping = {name: dtype for dtype, name in _FLOATING_DTYPES.items()}
    key = value.lower()
    if key not in mapping:
        raise ValueError(f"unknown dtype {value!r}; expected one of {sorted(mapping)}")
    return mapping[key]


def dtype_to_str(value: torch.dtype) -> str:
    if value not in _FLOATING_DTYPES:
        raise ValueError(f"unsupported dtype {value!r}")
    return _FLOATING_DTYPES[value]
