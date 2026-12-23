"""Engine integration: batching equality, lifecycle, budgets and failure modes."""

from __future__ import annotations

import pytest
import torch

from mini_llm_infra.config import CacheConfig, ModelConfig, SchedulerConfig
from mini_llm_infra.engine import InferenceEngine
from mini_llm_infra.model.transformer import CausalLMModel
from mini_llm_infra.request import FinishReason, GenerateRequest, SamplingParams


def _engine(
    model_config: ModelConfig,
    model: CausalLMModel,
    *,
    num_blocks: int = 16,
    block_size: int = 4,
    max_num_seqs: int = 4,
    max_num_batched_tokens: int = 128,
    mode: str = "continuous",
    backend: str = "paged",
    max_stalled_steps: int = 4,
    chunked_prefill: bool = False,
    enable_preemption: bool = False,
    enable_prefix_cache: bool = False,
    prefix_cache_blocks: int | None = None,
) -> InferenceEngine:
    if backend == "contiguous":
        cache_config = CacheConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            dtype=torch.float32,
            backend="contiguous",
            device="cpu",
            max_num_seqs=max_num_seqs,
            max_seq_len=(num_blocks * block_size) // max_num_seqs,
        )
    else:
        cache_config = CacheConfig(
            block_size=block_size,
            num_blocks=num_blocks,
            dtype=torch.float32,
            backend=backend,  # type: ignore[arg-type]
            device="cpu",
            max_num_seqs=max_num_seqs,
        )
    scheduler_config = SchedulerConfig(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=max_num_batched_tokens,
        chunked_prefill=chunked_prefill,
        enable_preemption=enable_preemption,
        enable_prefix_cache=enable_prefix_cache,
        prefix_cache_blocks=prefix_cache_blocks,
    )
    return InferenceEngine.from_config(
        model_config,
        cache_config,
        scheduler_config,
        model=model,
        batching_mode=mode,  # type: ignore[arg-type]
        max_stalled_steps=max_stalled_steps,
    )


def test_single_request_completes_with_requested_length(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    engine = _engine(tiny_config, tiny_model)
    outputs = engine.generate(
        [GenerateRequest(prompt=[1, 2, 3, 4], sampling_params=SamplingParams(max_new_tokens=6))]
    )
    assert len(outputs) == 1
    output = outputs[0]
    assert len(output.token_ids if hasattr(output, "token_ids") else output.output_token_ids) == 6
    assert output.finish_reason is FinishReason.LENGTH
    assert output.metrics.ttft_ms is not None and output.metrics.e2e_ms is not None
    assert output.metrics.num_prompt_tokens == 4
    assert output.metrics.num_output_tokens == 6


def test_stop_token_ends_request_early(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    engine = _engine(tiny_config, tiny_model)
    request_id = engine.add_request([1, 2, 3], SamplingParams(max_new_tokens=10))
    engine.step()  # prefill -> first token
    request = engine.request(request_id)
    stop_token = request.output_token_ids[-1]
    engine.reset()
    engine = _engine(tiny_config, tiny_model)
    outputs = engine.generate(
        [
            GenerateRequest(
                prompt=[1, 2, 3],
                sampling_params=SamplingParams(max_new_tokens=10, stop_token_ids=(stop_token,)),
            )
        ]
    )
    assert outputs[0].finish_reason is FinishReason.STOP
    assert outputs[0].output_token_ids[-1] == stop_token
    assert len(outputs[0].output_token_ids) == 1


def test_batched_matches_serial(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    prompts = [[1, 2, 3], [4, 5, 6, 7, 8], [9, 10]]
    params = SamplingParams(max_new_tokens=4)

    batched = _engine(tiny_config, tiny_model, max_num_seqs=4)
    batched_out = batched.generate(
        [
            GenerateRequest(prompt=p, sampling_params=params, request_id=f"r{index}")
            for index, p in enumerate(prompts)
        ]
    )

    serial_tokens: dict[str, list[int]] = {}
    for index, prompt in enumerate(prompts):
        serial = _engine(tiny_config, tiny_model, max_num_seqs=1, mode="serial")
        out = serial.generate(
            [GenerateRequest(prompt=prompt, sampling_params=params, request_id=f"r{index}")]
        )[0]
        serial_tokens[f"r{index}"] = out.output_token_ids

    by_id = {out.request_id: out.output_token_ids for out in batched_out}
    for request_id, tokens in serial_tokens.items():
        assert by_id[request_id] == tokens, f"batching changed tokens for {request_id}"


@pytest.mark.parametrize("backend", ["paged", "contiguous"])
def test_all_blocks_released_after_generation(
    tiny_model: CausalLMModel, tiny_config: ModelConfig, backend: str
) -> None:
    engine = _engine(tiny_config, tiny_model, backend=backend, max_num_seqs=3)
    engine.generate(
        [
            GenerateRequest(prompt=[1, 2, 3, 4], sampling_params=SamplingParams(max_new_tokens=5)),
            GenerateRequest(prompt=[5, 6], sampling_params=SamplingParams(max_new_tokens=2)),
        ]
    )
    assert engine.allocator.num_free_blocks == engine.allocator.num_blocks
    assert engine.scheduler.num_running == 0
    assert engine.scheduler.num_waiting == 0
    for request in engine._requests.values():  # noqa: SLF001 - test inspects lifecycle
        assert request.block_table is None


def test_tight_token_budget_still_completes(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    engine = _engine(tiny_config, tiny_model, max_num_batched_tokens=4)
    outputs = engine.generate(
        [
            GenerateRequest(prompt=[1, 2, 3, 4], sampling_params=SamplingParams(max_new_tokens=3)),
            GenerateRequest(prompt=[5, 6, 7], sampling_params=SamplingParams(max_new_tokens=3)),
        ]
    )
    assert all(len(out.output_token_ids) == 3 for out in outputs)
    # The second prompt cannot share a step's budget with the first, so the two
    # requests are prefilled in separate steps.
    assert engine.stats.prefill_steps == 2


def test_prompt_longer_than_token_budget_is_rejected(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    engine = _engine(tiny_config, tiny_model, max_num_batched_tokens=4)
    engine.add_request([1, 2, 3, 4, 5, 6], SamplingParams(max_new_tokens=2))
    with pytest.raises(RuntimeError, match="scheduled no work"):
        engine.step()


def test_kv_exhaustion_raises_clear_error(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    engine = _engine(tiny_config, tiny_model, num_blocks=2, block_size=4, max_stalled_steps=2)
    engine.add_request([1, 2, 3, 4, 5, 6], SamplingParams(max_new_tokens=5))
    with pytest.raises(RuntimeError, match="could not grow its KV cache"):
        while engine.has_unfinished_requests():
            engine.step()


def test_abort_waiting_request(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    engine = _engine(tiny_config, tiny_model, max_num_seqs=1)
    first = engine.add_request([1, 2, 3], SamplingParams(max_new_tokens=3))
    second = engine.add_request([4, 5, 6], SamplingParams(max_new_tokens=3))
    assert engine.scheduler.num_waiting == 2  # nothing is scheduled until step()
    assert engine.abort_request(second) is True
    assert engine.abort_request(second) is False  # already gone
    outputs = []
    while engine.has_unfinished_requests():
        outputs.extend(engine.step())
    assert [out.request_id for out in outputs] == [first]
    assert outputs[0].error is None


def test_duplicate_request_id_rejected(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    engine = _engine(tiny_config, tiny_model)
    engine.add_request([1, 2], SamplingParams(max_new_tokens=1), request_id="dup")
    with pytest.raises(ValueError, match="duplicate request_id"):
        engine.add_request([3, 4], SamplingParams(max_new_tokens=1), request_id="dup")


def test_string_prompt_requires_tokenizer(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    engine = _engine(tiny_config, tiny_model)
    with pytest.raises(ValueError, match="tokenizer"):
        engine.add_request("hello", SamplingParams(max_new_tokens=1))


def test_seeded_sampling_is_reproducible(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    params = SamplingParams(max_new_tokens=5, temperature=0.8, top_k=10, seed=123)
    first = _engine(tiny_config, tiny_model).generate(
        [GenerateRequest(prompt=[2, 3, 4], sampling_params=params)]
    )
    second = _engine(tiny_config, tiny_model).generate(
        [GenerateRequest(prompt=[2, 3, 4], sampling_params=params)]
    )
    assert first[0].output_token_ids == second[0].output_token_ids


@pytest.mark.parametrize("mode", ["serial", "static", "continuous"])
def test_all_batching_modes_produce_identical_greedy_tokens(
    tiny_model: CausalLMModel, tiny_config: ModelConfig, mode: str
) -> None:
    params = SamplingParams(max_new_tokens=4)
    prompts = [[1, 2, 3], [4, 5, 6, 7]]
    reference = _engine(tiny_config, tiny_model, mode="continuous").generate(
        [GenerateRequest(prompt=p, sampling_params=params, request_id=f"r{i}") for i, p in enumerate(prompts)]
    )
    other = _engine(tiny_config, tiny_model, mode=mode, max_num_seqs=2).generate(
        [GenerateRequest(prompt=p, sampling_params=params, request_id=f"r{i}") for i, p in enumerate(prompts)]
    )
    reference_map = {o.request_id: o.output_token_ids for o in reference}
    other_map = {o.request_id: o.output_token_ids for o in other}
    assert reference_map == other_map


def test_engine_reset_restores_state(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    engine = _engine(tiny_config, tiny_model)
    engine.generate([GenerateRequest(prompt=[1, 2], sampling_params=SamplingParams(max_new_tokens=2))])
    engine.reset()
    assert engine.stats.steps == 0
    assert engine.outputs() == {}
    assert engine.allocator.num_free_blocks == engine.allocator.num_blocks
    assert torch.all(engine.cache.storage == 0)
    outputs = engine.generate(
        [GenerateRequest(prompt=[1, 2], sampling_params=SamplingParams(max_new_tokens=2))]
    )
    assert len(outputs) == 1


def test_metrics_are_consistent(tiny_model: CausalLMModel, tiny_config: ModelConfig) -> None:
    engine = _engine(tiny_config, tiny_model)
    output = engine.generate(
        [GenerateRequest(prompt=[1, 2, 3, 4, 5], sampling_params=SamplingParams(max_new_tokens=4))]
    )[0]
    metrics = output.metrics
    assert metrics.num_prompt_tokens == 5
    assert metrics.num_output_tokens == 4
    assert metrics.ttft_ms is not None and metrics.ttft_ms > 0
    assert metrics.tpot_ms is not None and metrics.e2e_ms is not None
    assert metrics.e2e_ms >= metrics.ttft_ms
    assert metrics.queue_wait_ms is not None and metrics.queue_wait_ms >= 0
    assert metrics.decode_steps >= 3


def test_chunked_prefill_matches_unchunked_generation(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]
    params = SamplingParams(max_new_tokens=4)
    requests = [
        GenerateRequest(prompt=prompt, sampling_params=params, request_id=f"r{i}")
        for i, prompt in enumerate(prompts)
    ]
    baseline = _engine(tiny_config, tiny_model, num_blocks=16, max_num_batched_tokens=128)
    expected = {out.request_id: out.output_token_ids for out in baseline.generate(requests)}
    chunked = _engine(
        tiny_config,
        tiny_model,
        num_blocks=16,
        max_num_batched_tokens=4,
        chunked_prefill=True,
    )
    actual = {out.request_id: out.output_token_ids for out in chunked.generate(requests)}
    assert actual == expected
    assert chunked.scheduler.stats["prefill_steps"] > baseline.scheduler.stats["prefill_steps"]


def test_preemption_engine_completes_and_matches_greedy_baseline(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    params = SamplingParams(max_new_tokens=3)
    requests = [
        GenerateRequest(prompt=[1, 2, 3, 4], sampling_params=params, request_id="a"),
        GenerateRequest(prompt=[5, 6, 7, 8], sampling_params=params, request_id="b"),
    ]
    baseline = _engine(tiny_config, tiny_model, num_blocks=8, max_num_seqs=2, max_num_batched_tokens=8)
    expected = {out.request_id: out.output_token_ids for out in baseline.generate(requests)}
    preempting = _engine(
        tiny_config,
        tiny_model,
        num_blocks=2,
        max_num_seqs=2,
        max_num_batched_tokens=8,
        enable_preemption=True,
    )
    actual = {out.request_id: out.output_token_ids for out in preempting.generate(requests)}
    assert actual == expected
    assert preempting.scheduler.stats["preemptions"] >= 1


def test_prefix_cache_reuses_prompt_and_matches_expected_output(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    params = SamplingParams(max_new_tokens=3)
    baseline = _engine(tiny_config, tiny_model, num_blocks=24, max_num_seqs=2, max_num_batched_tokens=64)
    expected = {
        out.request_id: out.output_token_ids
        for out in baseline.generate(
            [
                GenerateRequest(prompt=prompt, sampling_params=params, request_id="a"),
                GenerateRequest(prompt=prompt, sampling_params=params, request_id="b"),
            ]
        )
    }

    prefixed = _engine(
        tiny_config,
        tiny_model,
        num_blocks=24,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        enable_prefix_cache=True,
        prefix_cache_blocks=4,
    )
    prefixed.add_request(prompt, params, "a")
    prefixed.step()  # prefill a (no cache entry exists yet)
    first_block = prefixed.request("a").block_table.physical_block_ids[0]  # type: ignore[union-attr]

    prefixed.add_request(prompt, params, "b")
    prefixed.step()  # register a's prompt blocks; b reuses the matched prefix
    second = prefixed.request("b")
    assert second.block_table is not None
    assert second.block_table.physical_block_ids[0] == first_block
    assert prefixed.scheduler.stats["prefix_hits"] == 1
    assert prefixed.scheduler.stats["prefix_tokens_reused"] == 8
    assert prefixed.scheduler.stats["prefix_blocks_reused"] == 2

    while prefixed.has_unfinished_requests():
        prefixed.step()
    actual = {rid: out.output_token_ids for rid, out in prefixed.outputs().items()}
    assert actual == expected


def test_prefix_cache_chunked_prefill_reuses_prefix_and_matches(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    params = SamplingParams(max_new_tokens=2)
    baseline = _engine(
        tiny_config, tiny_model, num_blocks=24, max_num_seqs=1, max_num_batched_tokens=4, chunked_prefill=True
    )
    expected = baseline.generate([GenerateRequest(prompt=prompt, sampling_params=params, request_id="warm")])[
        0
    ].output_token_ids

    prefixed = _engine(
        tiny_config,
        tiny_model,
        num_blocks=24,
        max_num_seqs=1,
        max_num_batched_tokens=4,
        chunked_prefill=True,
        enable_prefix_cache=True,
        prefix_cache_blocks=3,
    )
    prefixed.add_request(prompt, params, "warm")
    while prefixed.has_unfinished_requests():
        prefixed.step()
    prefixed.add_request(prompt, params, "b")
    while prefixed.has_unfinished_requests():
        prefixed.step()
    assert prefixed.scheduler.stats["prefix_hits"] == 1
    assert prefixed.scheduler.stats["prefix_tokens_reused"] == 8
    assert prefixed.outputs()["b"].output_token_ids == expected


def test_prefix_cache_reset_clears_entries_and_refcounts(
    tiny_model: CausalLMModel, tiny_config: ModelConfig
) -> None:
    engine = _engine(
        tiny_config,
        tiny_model,
        num_blocks=24,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        enable_prefix_cache=True,
        prefix_cache_blocks=4,
    )
    engine.generate(
        [GenerateRequest(prompt=[1, 2, 3, 4, 5, 6, 7, 8], sampling_params=SamplingParams(max_new_tokens=1))]
    )
    assert engine.scheduler.prefix_cache is not None
    assert engine.scheduler.prefix_cache.num_cached_blocks == 2
    engine.reset()
    assert engine.scheduler.prefix_cache.num_cached_blocks == 0
    assert engine.scheduler.allocator.num_used_blocks == 0
    assert engine.scheduler.allocator.num_free_blocks == 24
    engine.scheduler.allocator.check_invariants()
