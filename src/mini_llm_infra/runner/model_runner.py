"""Model execution wrapper.

``ModelRunner`` is the only component that calls the transformer.  It keeps the
engine free of tensor-shape knowledge and gives benchmarks a single seam to
instrument (``runner.execute``).
"""

from __future__ import annotations

import torch

from mini_llm_infra.cache.base import KVCache
from mini_llm_infra.model.metadata import AttentionMetadata
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.runner.input_builder import ModelInput
from mini_llm_infra.utils.device import synchronize


class _DecodeGraph:
    """Static buffers + captured CUDA graph for one decode batch size."""

    def __init__(
        self, model: CausalLMModel, cache: KVCache, logits_dtype: torch.dtype, batch: ModelInput
    ) -> None:
        # Keep direct references rather than the ModelRunner: the runner owns
        # the graph states, and a back-reference would keep old graphs (and
        # their CUDA pools) alive across benchmark repeats until GC.
        self.model = model
        self.cache = cache
        self.logits_dtype = logits_dtype
        self.batch_size = batch.batch_size
        device = batch.input_ids.device
        assert cache is not None
        if batch.metadata.block_tables is None:
            raise ValueError("cuda graph decode requires metadata.block_tables")
        num_blocks = int(getattr(cache, "num_blocks", batch.metadata.block_tables.shape[1]))
        self.input_ids = torch.zeros((self.batch_size, 1), dtype=torch.long, device=device)
        self.positions = torch.zeros((self.batch_size, 1), dtype=torch.long, device=device)
        self.metadata = AttentionMetadata(
            phase="decode",
            q_lens=torch.ones(self.batch_size, dtype=torch.long, device=device),
            kv_lens=torch.ones(self.batch_size, dtype=torch.long, device=device),
            slot_mapping=torch.zeros(self.batch_size, dtype=torch.long, device=device),
            token_indices=torch.arange(self.batch_size, dtype=torch.long, device=device),
            block_tables=torch.zeros((self.batch_size, num_blocks), dtype=torch.long, device=device),
            logit_indices=torch.arange(self.batch_size, dtype=torch.long, device=device),
            needs_token_select=False,
            skip_validation=True,
        )
        # Prepare once so prepare()'s cached length is non-None during capture;
        # Attention then skips the per-layer slot-bound check in cache.write.
        self.metadata.prepare(1, cache=cache)
        self.graph: torch.cuda.CUDAGraph | None = None
        self.output: torch.Tensor | None = None

    def load(self, batch: ModelInput) -> None:
        self.input_ids.copy_(batch.input_ids)
        self.positions.copy_(batch.positions)
        incoming = batch.metadata
        self.metadata.q_lens.copy_(incoming.q_lens)
        self.metadata.kv_lens.copy_(incoming.kv_lens)
        self.metadata.slot_mapping.copy_(incoming.slot_mapping)
        if incoming.block_tables is None:
            raise ValueError("cuda graph decode requires metadata.block_tables")
        block_tables = self.metadata.block_tables
        if block_tables is None:
            raise ValueError("cuda graph decode requires a paged block table")
        width = incoming.block_tables.shape[1]
        if width > block_tables.shape[1]:
            raise ValueError(f"decode block table width {width} exceeds graph buffer {block_tables.shape[1]}")
        block_tables.zero_()
        block_tables[:, :width].copy_(incoming.block_tables)

    def _run_forward(self) -> torch.Tensor:
        logits = self.model.forward(
            self.input_ids,
            self.positions,
            cache=self.cache,
            metadata=self.metadata,
            logit_indices=self.metadata.logit_indices,
            validate_inputs=False,
            prepare_metadata=False,
        )
        if logits.dtype != self.logits_dtype:
            logits = logits.to(self.logits_dtype)
        return logits

    def capture(self, batch: ModelInput) -> None:
        self.load(batch)
        # Warmup on a side stream so Triton compilation and allocator warmup happen
        # before capture (they are host-side and cannot be captured).
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._run_forward()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = self._run_forward()

    def replay(self, batch: ModelInput) -> torch.Tensor:
        if self.graph is None or self.output is None:
            self.capture(batch)
        self.load(batch)
        if self.graph is None:
            raise RuntimeError("CUDA graph capture did not produce a graph")
        self.graph.replay()
        assert self.output is not None
        return self.output


class ModelRunner:
    """Runs prefill and decode forwards and returns per-request logits.

    Args:
        model: the transformer.
        cache: KV cache attached to every forward, or ``None`` for the
            no-cache reference path (used to prove cache correctness).
        logits_dtype: dtype of the returned logits (float32 by default, because
            sampling in fp16 loses precision on near-ties).
    """

    def __init__(
        self,
        model: CausalLMModel,
        cache: KVCache | None = None,
        *,
        logits_dtype: torch.dtype = torch.float32,
        use_cuda_graph: bool = False,
    ) -> None:
        self.model = model
        self.cache = cache
        self.logits_dtype = logits_dtype
        self.use_cuda_graph = bool(use_cuda_graph)
        self._decode_graphs: dict[int, _DecodeGraph] = {}

    def _graph_available(self, batch: ModelInput) -> bool:
        return (
            self.use_cuda_graph
            and self.cache is not None
            and self.model.device.type == "cuda"
            and getattr(self.model, "attention_backend_name", "") == "triton_paged"
            and getattr(self.cache, "storage_kind", "") == "paged"
            and batch.metadata.phase == "decode"
            and batch.metadata.block_tables is not None
        )

    @torch.inference_mode()
    def execute(self, batch: ModelInput) -> torch.Tensor:
        """Single forward pass; returns ``[batch, vocab_size]`` logits."""
        logits = self.model.forward(
            batch.input_ids,
            batch.positions,
            cache=self.cache,
            metadata=batch.metadata,
            logit_indices=batch.metadata.logit_indices,
        )
        if logits.dtype != self.logits_dtype:
            logits = logits.to(self.logits_dtype)
        return logits

    @torch.inference_mode()
    def prefill(self, batch: ModelInput) -> torch.Tensor:
        """Prefill a batch of prompts (``batch.metadata.phase == "prefill"``)."""
        if batch.metadata.phase != "prefill":
            raise ValueError(f"expected a prefill batch, got phase={batch.metadata.phase!r}")
        return self.execute(batch)

    @torch.inference_mode()
    def decode(self, batch: ModelInput) -> torch.Tensor:
        """Decode one token per request (``batch.metadata.phase == "decode"``)."""
        if batch.metadata.phase != "decode":
            raise ValueError(f"expected a decode batch, got phase={batch.metadata.phase!r}")
        if self._graph_available(batch):
            state = self._decode_graphs.get(batch.batch_size)
            if state is None:
                if self.cache is None:
                    raise RuntimeError("CUDA graph decode requires a cache")
                state = _DecodeGraph(self.model, self.cache, self.logits_dtype, batch)
                self._decode_graphs[batch.batch_size] = state
            return state.replay(batch)
        return self.execute(batch)

    def synchronize(self) -> None:
        """Wait for device work; used around timing boundaries."""
        synchronize(self.model.device)

    def memory_bytes(self) -> int | None:
        """Bytes held by the KV cache, or ``None`` without a cache."""
        return self.cache.memory_bytes() if self.cache is not None else None
