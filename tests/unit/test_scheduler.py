"""Scheduler behaviour under budgets, modes and completion (deterministic clock)."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.cache.allocator import BlockAllocator
from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig
from mini_llm_infra.request import FinishReason, Request, SamplingParams
from mini_llm_infra.scheduler.continuous import ContinuousScheduler


def _model_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=16,
        hidden_size=16,
        num_layers=1,
        num_attention_heads=2,
        num_kv_heads=2,
        head_dim=8,
        intermediate_size=16,
        max_position_embeddings=64,
    )


def _paged_config(num_blocks: int = 8, block_size: int = 4) -> CacheConfig:
    return CacheConfig(
        block_size=block_size,
        num_blocks=num_blocks,
        dtype=torch.float32,
        backend="paged",
        device="cpu",
    )


def _request(request_id: str, prompt_len: int, max_new_tokens: int = 4) -> Request:
    return Request(
        request_id=request_id,
        prompt_token_ids=list(range(1, prompt_len + 1)),
        sampling_params=SamplingParams(max_new_tokens=max_new_tokens),
    )


def _scheduler(
    *,
    num_blocks: int = 8,
    block_size: int = 4,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 64,
    mode: str = "continuous",
    backend: str = "paged",
    max_seq_len: int = 8,
    max_stalled_steps: int = 8,
    chunked_prefill: bool = False,
    enable_preemption: bool = False,
) -> ContinuousScheduler:
    if backend == "contiguous":
        cache_config = CacheConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            dtype=torch.float32,
            backend="contiguous",
            device="cpu",
            max_num_seqs=max_num_seqs,
            max_seq_len=max_seq_len,
        )
    else:
        cache_config = _paged_config(num_blocks, block_size)
    config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        chunked_prefill=chunked_prefill,
        enable_preemption=enable_preemption,
    )
    allocator = BlockAllocator(cache_config.num_blocks)
    return ContinuousScheduler(
        config,
        cache_config,
        allocator,
        mode=mode,
        max_stalled_steps=max_stalled_steps,  # type: ignore[arg-type]
    )


def test_fcfs_admits_in_order() -> None:
    scheduler = _scheduler()
    for index in range(3):
        scheduler.add_request(_request(f"r{index}", prompt_len=4))
    output = scheduler.schedule()
    assert output.prefill is not None
    assert output.prefill.request_ids == ["r0", "r1", "r2"]
    assert output.num_scheduled_tokens == 12


def test_max_num_seqs_is_respected() -> None:
    scheduler = _scheduler(max_num_seqs=2)
    for index in range(4):
        scheduler.add_request(_request(f"r{index}", prompt_len=4))
    output = scheduler.schedule()
    assert output.prefill is not None
    assert output.prefill.batch_size == 2
    assert scheduler.num_waiting == 2
    assert output.stats["admission_blocked_seqs"] >= 1


def test_token_budget_is_respected() -> None:
    scheduler = _scheduler(max_num_batched_tokens=10)
    scheduler.add_request(_request("a", 4))
    scheduler.add_request(_request("b", 8))
    output = scheduler.schedule()
    assert output.num_scheduled_tokens == 4  # b does not fit in the remaining budget
    assert scheduler.num_waiting == 1
    assert output.stats["admission_blocked_budget"] >= 1


def test_block_budget_blocks_admission() -> None:
    scheduler = _scheduler(num_blocks=3, block_size=4)
    scheduler.add_request(_request("a", 6))  # 2 blocks
    scheduler.add_request(_request("b", 6))  # needs 2 more, only 1 left
    output = scheduler.schedule()
    assert output.prefill is not None and output.prefill.request_ids == ["a"]
    assert scheduler.num_waiting == 1
    assert output.stats["admission_blocked_blocks"] == 1


def test_decode_uses_one_token_per_running_request() -> None:
    scheduler = _scheduler()
    scheduler.add_request(_request("a", 4, max_new_tokens=3))
    first = scheduler.schedule()
    assert first.prefill is not None and first.num_scheduled_tokens == 4
    second = scheduler.schedule()
    assert second.prefill is None and second.decode is not None
    assert second.decode.q_lens.tolist() == [1]
    assert second.decode.kv_lens.tolist() == [5]
    assert second.num_scheduled_tokens == 1


def test_kv_growth_adds_one_token_per_step() -> None:
    scheduler = _scheduler(num_blocks=8, block_size=4)
    request = _request("a", 4, max_new_tokens=10)
    scheduler.add_request(request)
    scheduler.schedule()
    assert request.block_table is not None
    assert request.block_table.num_tokens == 4
    scheduler.schedule()
    assert request.block_table.num_tokens == 5


def test_finish_request_releases_blocks() -> None:
    scheduler = _scheduler(num_blocks=4, block_size=4)
    request = _request("a", 8)
    scheduler.add_request(request)
    scheduler.schedule()
    assert scheduler.num_free_blocks == 2
    request.mark_finished(FinishReason.LENGTH, now=0.0)
    scheduler.finish_request(request)
    assert scheduler.num_free_blocks == 4
    assert scheduler.num_running == 0
    assert request.block_table is None


def test_static_mode_keeps_batch_pinned_until_all_finish() -> None:
    scheduler = _scheduler(mode="static", num_blocks=8)
    short = _request("short", 4, max_new_tokens=1)
    long = _request("long", 4, max_new_tokens=6)
    scheduler.add_request(short)
    scheduler.add_request(long)
    output = scheduler.schedule()
    assert output.prefill is not None and len(output.prefill.requests) == 2

    short.mark_finished(FinishReason.LENGTH, now=1.0)
    released = scheduler.drain_finished(now=1.0)
    assert released == []  # batch is still pinned by the long request
    assert scheduler.num_running == 2
    assert scheduler.num_free_blocks == 6

    new_request = _request("newcomer", 4, max_new_tokens=2)
    scheduler.add_request(new_request)
    assert scheduler.schedule().prefill is None  # no admission while batch is pinned

    long.mark_finished(FinishReason.LENGTH, now=2.0)
    released = scheduler.drain_finished(now=2.0)
    assert {r.request_id for r in released} == {"short", "long"}
    assert scheduler.num_free_blocks == 8


def test_serial_mode_runs_one_request_at_a_time() -> None:
    scheduler = _scheduler(mode="serial")
    scheduler.add_request(_request("a", 4, max_new_tokens=2))
    scheduler.add_request(_request("b", 4, max_new_tokens=2))
    first = scheduler.schedule()
    assert first.prefill is not None and first.prefill.request_ids == ["a"]
    second = scheduler.schedule()
    assert second.prefill is None and second.decode is not None
    first.prefill.requests[0].mark_finished(FinishReason.LENGTH, now=1.0)
    scheduler.finish_request(first.prefill.requests[0])
    third = scheduler.schedule()
    assert third.prefill is not None and third.prefill.request_ids == ["b"]


def test_continuous_mode_admits_new_request_while_decoding() -> None:
    scheduler = _scheduler(mode="continuous", num_blocks=8)
    scheduler.add_request(_request("a", 4, max_new_tokens=6))
    scheduler.schedule()
    scheduler.add_request(_request("b", 4, max_new_tokens=2))
    output = scheduler.schedule()
    assert output.prefill is not None and output.prefill.request_ids == ["b"]
    assert output.decode is not None and output.decode.request_ids == ["a"]


def test_kv_exhaustion_raises_after_max_stalled_steps() -> None:
    scheduler = _scheduler(num_blocks=2, block_size=4, max_stalled_steps=2)
    request = _request("a", 8, max_new_tokens=5)  # fills the pool exactly
    scheduler.add_request(request)
    scheduler.schedule()
    for _ in range(1):  # the first stalled step is tolerated
        output = scheduler.schedule()
        assert output.decode is None
        assert output.stats["starved_steps"] == 1
    with pytest.raises(RuntimeError, match="could not grow its KV cache"):
        scheduler.schedule()


def test_contiguous_mode_reserves_a_full_region() -> None:
    scheduler = _scheduler(backend="contiguous", num_blocks=8, block_size=4, max_seq_len=16, max_num_seqs=2)
    first = _request("a", 4)
    second = _request("b", 4)
    scheduler.add_request(first)
    scheduler.add_request(second)
    output = scheduler.schedule()
    assert output.prefill is not None and output.prefill.batch_size == 2
    # Every request reserves its whole 16-token region even though it used 4 tokens.
    assert first.block_table is not None
    assert first.block_table.num_blocks == 4
    assert first.block_table.num_physical_slots - first.block_table.num_tokens == 12
    assert scheduler.num_free_blocks == 0


def test_abort_unknown_and_queued() -> None:
    scheduler = _scheduler()
    request = _request("a", 4)
    scheduler.add_request(request)
    assert scheduler.abort_request("missing") is False
    assert scheduler.abort_request("a") is True
    assert scheduler.num_waiting == 0


def test_illegal_request_registration() -> None:
    scheduler = _scheduler()
    request = _request("a", 4)
    request.mark_running()
    with pytest.raises(ValueError, match="must be WAITING"):
        scheduler.add_request(request)


def test_schedule_is_empty_when_idle() -> None:
    scheduler = _scheduler()
    output = scheduler.schedule()
    assert output.is_empty
    assert output.num_scheduled_tokens == 0


def test_slot_mapping_matches_block_table() -> None:
    scheduler = _scheduler()
    request = _request("a", 6)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert request.block_table is not None
    expected = request.block_table.slots_for(0, 6)
    assert output.prefill is not None
    assert torch.equal(output.prefill.slot_mapping, expected)


def test_chunked_prefill_splits_prompt_and_only_decodes_after_completion() -> None:
    scheduler = _scheduler(max_num_batched_tokens=4, chunked_prefill=True)
    request = _request("a", 10, max_new_tokens=2)
    scheduler.add_request(request)

    first = scheduler.schedule()
    assert first.prefill is not None and first.decode is None
    assert first.prefill.q_lens.tolist() == [4]
    assert first.prefill.kv_lens.tolist() == [4]
    assert first.prefill.token_starts == [0]
    assert request.prefill_tokens_done == 4
    assert request.block_table is not None and request.block_table.num_tokens == 10

    second = scheduler.schedule()
    assert second.prefill is not None and second.prefill.q_lens.tolist() == [4]
    assert second.prefill.kv_lens.tolist() == [8]
    assert second.prefill.token_starts == [4]

    third = scheduler.schedule()
    assert third.prefill is not None and third.prefill.q_lens.tolist() == [2]
    assert third.prefill.kv_lens.tolist() == [10]
    assert third.prefill.token_starts == [8]
    assert request.prefill_tokens_done == 10
    assert request.num_prefill_steps == 3

    request.output_token_ids.append(1)
    fourth = scheduler.schedule()
    assert fourth.prefill is None and fourth.decode is not None
    assert fourth.decode.q_lens.tolist() == [1]
    assert fourth.decode.kv_lens.tolist() == [11]


def test_chunked_prefill_respects_budget_across_requests() -> None:
    scheduler = _scheduler(max_num_batched_tokens=6, chunked_prefill=True)
    first = _request("a", 10, max_new_tokens=1)
    second = _request("b", 10, max_new_tokens=1)
    scheduler.add_request(first)
    scheduler.add_request(second)
    out = scheduler.schedule()
    assert out.prefill is not None
    assert out.prefill.request_ids == ["a"]
    assert out.prefill.q_lens.tolist() == [6]
    assert out.prefill.token_starts == [0]
    assert scheduler.num_waiting == 1


def test_preemption_releases_victim_blocks_and_recomputes_later() -> None:
    scheduler = _scheduler(
        num_blocks=2,
        block_size=4,
        max_num_batched_tokens=8,
        max_num_seqs=2,
        enable_preemption=True,
    )
    first = _request("a", 4, max_new_tokens=3)
    second = _request("b", 4, max_new_tokens=3)
    scheduler.add_request(first)
    scheduler.add_request(second)
    scheduler.schedule()  # both prompts occupy one block each; free=0
    assert scheduler.num_free_blocks == 0

    decode = scheduler.schedule()
    assert decode.decode is not None
    assert decode.decode.request_ids == ["a"]  # b was the victim
    assert scheduler.stats["preemptions"] == 1
    assert second.status.value == "waiting"
    assert second.block_table is None
    assert second.prefill_tokens_done == 0
    assert second.output_token_ids == []
    assert scheduler.num_waiting == 1


def test_preemption_can_be_disabled() -> None:
    scheduler = _scheduler(
        num_blocks=2,
        block_size=4,
        max_num_batched_tokens=8,
        max_num_seqs=2,
        max_stalled_steps=3,
        enable_preemption=False,
    )
    scheduler.add_request(_request("a", 4, max_new_tokens=3))
    scheduler.add_request(_request("b", 4, max_new_tokens=3))
    scheduler.schedule()
    out = scheduler.schedule()
    assert out.decode is None
    assert out.stats["preemptions"] == 0
    assert out.num_stalled == 2


def test_preemption_rolls_back_an_already_scheduled_victim() -> None:
    scheduler = _scheduler(
        num_blocks=3,
        block_size=4,
        max_num_batched_tokens=8,
        max_num_seqs=2,
        enable_preemption=True,
    )
    first = _request("a", 4, max_new_tokens=3)
    second = _request("b", 4, max_new_tokens=3)
    scheduler.add_request(first)
    scheduler.add_request(second)
    scheduler.schedule()  # two prompt blocks; one block remains free

    out = scheduler.schedule()
    assert out.decode is not None
    assert out.decode.request_ids == ["b"]
    assert first.status.value == "waiting"
    assert first.block_table is None
    assert scheduler.stats["preemptions"] == 1
    assert scheduler.num_waiting == 1
