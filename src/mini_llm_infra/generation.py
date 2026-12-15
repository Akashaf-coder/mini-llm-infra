"""Reference generation paths without the scheduler.

Two functions live here because they are the *controls* of the whole project:

* :func:`generate_greedy_no_cache` -- recompute the full prefix every step.  Slow,
  obviously correct, and the basis of every "KV cache changed nothing" claim.
* :func:`generate_greedy_with_cache` -- prefill once, then decode one token per
  step.  Uses the real cache classes and the real model, but bypasses the
  scheduler so that KV-cache benchmarks are not polluted by scheduling costs.

Both return per-token latencies so the first token (TTFT) can be separated from
the rest (ITL/TPOT) -- the report never merges those two numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from mini_llm_infra.cache.allocator import BlockAllocator, ContiguousBlockAllocator
from mini_llm_infra.cache.base import KVCache
from mini_llm_infra.cache.block_table import BlockTable
from mini_llm_infra.model.metadata import AttentionMetadata
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.utils.device import synchronize
from mini_llm_infra.utils.timing import Timer


@dataclass
class GenerationResult:
    """Tokens produced by a reference generation loop, plus its timings.

    Attributes:
        token_ids: generated tokens (excluding the prompt).
        prefill_ms: prompt processing time (``None`` for the no-cache path, where
            there is no distinct prefill phase).
        token_latencies_ms: latency of every *step* after the first token.
        ttft_ms: arrival-to-first-token latency.
        num_forward_tokens: tokens fed through the transformer (the work done).
        peak_kv_bytes: cache bytes touched, if a cache was used.
    """

    token_ids: list[int]
    prefill_ms: float | None
    token_latencies_ms: list[float] = field(default_factory=list)
    ttft_ms: float = 0.0
    num_forward_tokens: int = 0
    peak_kv_bytes: int | None = None

    @property
    def num_output_tokens(self) -> int:
        return len(self.token_ids)

    @property
    def forward_tokens_per_output_token(self) -> float:
        if not self.token_ids:
            return 0.0
        return self.num_forward_tokens / len(self.token_ids)


@dataclass
class BatchGenerationResult:
    """Output of the batched no-cache reference path.

    ``token_ids`` is in prompt order; ``steps`` and ``num_forward_tokens`` make
    the amount of recomputation visible in the batch-size experiment.
    """

    token_ids: list[list[int]]
    steps: int = 0
    num_forward_tokens: int = 0


def _should_stop(token: int, produced: int, max_new_tokens: int, stop_token_ids: tuple[int, ...]) -> bool:
    return produced >= max_new_tokens or token in stop_token_ids


@torch.inference_mode()
def forward_no_cache(model: CausalLMModel, token_ids: list[int]) -> torch.Tensor:
    """Full-prefix forward; returns ``[seq, vocab_size]`` logits."""
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    device = model.device
    input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    positions = torch.arange(len(token_ids), dtype=torch.long, device=device).unsqueeze(0)
    logits = model.forward(input_ids, positions)
    return logits[0]


@torch.inference_mode()
def generate_greedy_batch_no_cache(
    model: CausalLMModel,
    prompt_token_ids: list[list[int]],
    max_new_tokens: int,
    *,
    stop_token_ids: tuple[int, ...] = (),
) -> BatchGenerationResult:
    """Batched full-prefix greedy generation (the missing uncached baseline).

    Right-pads the batch to the longest current context and feeds the whole
    context through the model on every step.  Padding is masked using the same
    metadata contract as the cached path, so the comparison changes only the
    cache, not the model.
    """
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    if not prompt_token_ids:
        raise ValueError("prompt_token_ids must contain at least one prompt")
    if any(not prompt for prompt in prompt_token_ids):
        raise ValueError("prompt_token_ids must not contain empty prompts")
    device = model.device
    sequences = [list(prompt) for prompt in prompt_token_ids]
    outputs: list[list[int]] = [[] for _ in sequences]
    active = [True] * len(sequences)
    total_forward_tokens = 0
    steps = 0
    for _ in range(max_new_tokens):
        lengths = [len(sequence) for sequence in sequences]
        width = max(lengths)
        batch = len(sequences)
        input_ids = torch.zeros((batch, width), dtype=torch.long, device=device)
        positions = torch.zeros((batch, width), dtype=torch.long, device=device)
        for row, sequence in enumerate(sequences):
            length = len(sequence)
            input_ids[row, :length] = torch.tensor(sequence, dtype=torch.long, device=device)
            positions[row, :length] = torch.arange(length, dtype=torch.long, device=device)
        lengths_tensor = torch.tensor(lengths, dtype=torch.long, device=device)
        metadata = AttentionMetadata(
            phase="prefill",
            q_lens=lengths_tensor,
            kv_lens=lengths_tensor.clone(),
            slot_mapping=torch.empty(0, dtype=torch.long, device=device),
            token_indices=torch.arange(batch * width, dtype=torch.long, device=device),
            block_tables=None,
            logit_indices=torch.tensor(
                [row * width + lengths[row] - 1 for row in range(batch)],
                dtype=torch.long,
                device=device,
            ),
            needs_token_select=False,
        )
        logits = model.forward(
            input_ids,
            positions,
            cache=None,
            metadata=metadata,
            logit_indices=metadata.logit_indices,
        )
        tokens = torch.argmax(logits.float(), dim=-1).tolist()
        total_forward_tokens += sum(lengths)
        steps += 1
        any_active = False
        for row, token in enumerate(tokens):
            if not active[row]:
                continue
            outputs[row].append(int(token))
            sequences[row].append(int(token))
            if _should_stop(int(token), len(outputs[row]), max_new_tokens, stop_token_ids):
                active[row] = False
            else:
                any_active = True
        if not any_active:
            break
    return BatchGenerationResult(token_ids=outputs, steps=steps, num_forward_tokens=total_forward_tokens)


@torch.inference_mode()
def generate_greedy_no_cache(
    model: CausalLMModel,
    prompt_token_ids: list[int],
    max_new_tokens: int,
    *,
    stop_token_ids: tuple[int, ...] = (),
) -> GenerationResult:
    """Reference greedy generation: every step recomputes the whole prefix."""
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    device = model.device
    synchronize(device)
    result = GenerationResult(token_ids=[], prefill_ms=None)
    tokens = list(prompt_token_ids)
    forward_tokens = 0

    with Timer(device) as first:
        logits = forward_no_cache(model, tokens)
        forward_tokens += len(tokens)
        token = int(torch.argmax(logits[-1]).item())
    result.ttft_ms = first.elapsed_ms
    synchronize(device)
    result.token_ids.append(token)
    produced = 1
    if _should_stop(token, produced, max_new_tokens, stop_token_ids):
        result.num_forward_tokens = forward_tokens
        return result

    while produced < max_new_tokens:
        tokens.append(token)
        with Timer(device) as step:
            logits = forward_no_cache(model, tokens)
            forward_tokens += len(tokens)
            token = int(torch.argmax(logits[-1]).item())
        result.token_latencies_ms.append(step.elapsed_ms)
        result.token_ids.append(token)
        produced += 1
        if token in stop_token_ids:
            break
    result.num_forward_tokens = forward_tokens
    return result


@torch.inference_mode()
def generate_greedy_with_cache(
    model: CausalLMModel,
    cache: KVCache,
    prompt_token_ids: list[int],
    max_new_tokens: int,
    *,
    stop_token_ids: tuple[int, ...] = (),
    request_id: str = "ref",
    reset_cache: bool = True,
) -> GenerationResult:
    """Greedy generation with a real KV cache, without scheduler involvement."""
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    if not prompt_token_ids:
        raise ValueError("prompt_token_ids must not be empty")
    device = model.device
    if reset_cache:
        cache.reset()

    block_size = cache.block_size
    total_tokens = len(prompt_token_ids) + max_new_tokens
    num_blocks = (total_tokens + block_size - 1) // block_size + 1
    allocator: BlockAllocator = (
        ContiguousBlockAllocator(num_blocks)
        if getattr(cache, "storage_kind", "") == "contiguous"
        else BlockAllocator(num_blocks)
    )
    table = BlockTable(request_id, block_size, allocator, capacity_blocks=num_blocks)

    result = GenerationResult(token_ids=[], prefill_ms=None)
    prompt = torch.tensor([prompt_token_ids], dtype=torch.long, device=device)
    prompt_len = len(prompt_token_ids)

    # ---- prefill ---------------------------------------------------------
    slots = table.append_slots(prompt_len)
    metadata = AttentionMetadata(
        phase="prefill",
        q_lens=torch.tensor([prompt_len], dtype=torch.long, device=device),
        kv_lens=torch.tensor([prompt_len], dtype=torch.long, device=device),
        slot_mapping=slots.to(device),
        token_indices=torch.arange(prompt_len, dtype=torch.long, device=device),
        block_tables=(
            table.block_table_tensor(table.num_blocks).unsqueeze(0).to(device)
            if getattr(cache, "storage_kind", "") == "paged"
            else None
        ),
        logit_indices=torch.tensor([prompt_len - 1], dtype=torch.long, device=device),
    )
    positions = torch.arange(prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    synchronize(device)
    with Timer(device) as prefill:
        logits = model.forward(
            prompt, positions, cache=cache, metadata=metadata, logit_indices=metadata.logit_indices
        )
        token = int(torch.argmax(logits[0]).item())
    result.prefill_ms = prefill.elapsed_ms
    result.ttft_ms = prefill.elapsed_ms
    result.token_ids.append(token)

    # ---- decode ----------------------------------------------------------
    produced = 1
    kv_len = prompt_len
    while produced < max_new_tokens and token not in stop_token_ids:
        kv_len += 1
        slots = table.append_slots(1)
        metadata = AttentionMetadata(
            phase="decode",
            q_lens=torch.tensor([1], dtype=torch.long, device=device),
            kv_lens=torch.tensor([kv_len], dtype=torch.long, device=device),
            slot_mapping=slots.to(device),
            token_indices=torch.zeros(1, dtype=torch.long, device=device),
            block_tables=(
                table.block_table_tensor(table.num_blocks).unsqueeze(0).to(device)
                if getattr(cache, "storage_kind", "") == "paged"
                else None
            ),
            logit_indices=torch.zeros(1, dtype=torch.long, device=device),
            needs_token_select=False,
        )
        step_input = torch.tensor([[token]], dtype=torch.long, device=device)
        step_positions = torch.tensor([[kv_len - 1]], dtype=torch.long, device=device)
        with Timer(device) as step:
            logits = model.forward(
                step_input,
                step_positions,
                cache=cache,
                metadata=metadata,
                logit_indices=metadata.logit_indices,
            )
            token = int(torch.argmax(logits[0]).item())
        result.token_latencies_ms.append(step.elapsed_ms)
        result.token_ids.append(token)
        produced += 1

    result.num_forward_tokens = prompt_len + max(0, produced - 1)
    result.peak_kv_bytes = cache.memory_bytes() and int(
        model.config.cache_bytes(prompt_len + max(0, produced - 1), cache.dtype)
    )
    return result


@torch.inference_mode()
def cached_step_logits(
    model: CausalLMModel,
    cache: KVCache,
    token_ids: list[int],
    prompt_len: int,
) -> list[torch.Tensor]:
    """Logits produced by a *cached* pipeline for every position of ``token_ids``.

    Step 0 prefills ``token_ids[:prompt_len]`` (one logits row per prompt
    position).  Steps 1..N decode one token each -- ``token_ids[prompt_len + i]``
    -- in the same way the engine would.

    Returns:
        ``[token_ids[0..prompt_len-1] logits (prompt_len rows), decode rows...]``
        flattened into one list of ``[vocab]`` tensors, total length
        ``len(token_ids)``.

    This is the helper behind every "cached == uncached" and "ours == HF" claim:
    it produces exactly one logits row per sequence position.
    """
    if prompt_len <= 0 or prompt_len > len(token_ids):
        raise ValueError(f"prompt_len={prompt_len} invalid for {len(token_ids)} tokens")
    cache.reset()

    block_size = cache.block_size
    num_blocks = (len(token_ids) + block_size - 1) // block_size + 1
    allocator: BlockAllocator = (
        ContiguousBlockAllocator(num_blocks)
        if getattr(cache, "storage_kind", "") == "contiguous"
        else BlockAllocator(num_blocks)
    )
    table = BlockTable("parity", block_size, allocator, capacity_blocks=num_blocks)
    paged = getattr(cache, "storage_kind", "") == "paged"
    device = model.device

    rows: list[torch.Tensor] = []
    slots = table.append_slots(prompt_len)
    metadata = AttentionMetadata(
        phase="prefill",
        q_lens=torch.tensor([prompt_len], dtype=torch.long, device=device),
        kv_lens=torch.tensor([prompt_len], dtype=torch.long, device=device),
        slot_mapping=slots.to(device),
        token_indices=torch.arange(prompt_len, dtype=torch.long, device=device),
        block_tables=(table.block_table_tensor(table.num_blocks).unsqueeze(0).to(device) if paged else None),
    )
    prompt = torch.tensor([token_ids[:prompt_len]], dtype=torch.long, device=device)
    positions = torch.arange(prompt_len, dtype=torch.long, device=device).unsqueeze(0)
    logits = model.forward(prompt, positions, cache=cache, metadata=metadata)
    rows.extend(logits[0].unbind(0))

    for offset in range(prompt_len, len(token_ids)):
        kv_len = table.num_tokens + 1
        slots = table.append_slots(1)
        metadata = AttentionMetadata(
            phase="decode",
            q_lens=torch.tensor([1], dtype=torch.long, device=device),
            kv_lens=torch.tensor([kv_len], dtype=torch.long, device=device),
            slot_mapping=slots.to(device),
            token_indices=torch.zeros(1, dtype=torch.long, device=device),
            block_tables=(
                table.block_table_tensor(table.num_blocks).unsqueeze(0).to(device) if paged else None
            ),
            logit_indices=torch.zeros(1, dtype=torch.long, device=device),
            needs_token_select=False,
        )
        step_input = torch.tensor([[token_ids[offset]]], dtype=torch.long, device=device)
        step_positions = torch.tensor([[kv_len - 1]], dtype=torch.long, device=device)
        logits = model.forward(
            step_input,
            step_positions,
            cache=cache,
            metadata=metadata,
            logit_indices=metadata.logit_indices,
        )
        rows.append(logits[0])
    table.release()
    return rows
