"""Request state machine and metric arithmetic."""

from __future__ import annotations

import pytest

from mini_llm_infra.request import (
    FinishReason,
    Request,
    RequestStatus,
    SamplingParams,
)


def _request(max_new_tokens: int = 4, stop: tuple[int, ...] = ()) -> Request:
    return Request(
        request_id="r1",
        prompt_token_ids=[1, 2, 3],
        sampling_params=SamplingParams(max_new_tokens=max_new_tokens, stop_token_ids=stop),
        arrival_time=1.0,
    )


def test_status_transitions() -> None:
    request = _request()
    request.mark_running()
    assert request.status is RequestStatus.RUNNING
    request.mark_finished(FinishReason.LENGTH, now=2.0)
    assert request.status is RequestStatus.FINISHED
    with pytest.raises(RuntimeError, match="illegal status transition"):
        request.mark_running()


def test_illegal_transition_from_waiting_to_finished() -> None:
    request = _request()
    with pytest.raises(RuntimeError, match="illegal status transition"):
        request.transition_to(RequestStatus.FINISHED)


def test_cannot_transition_to_same_status() -> None:
    request = _request()
    with pytest.raises(ValueError, match="already"):
        request.transition_to(RequestStatus.WAITING)


def test_append_token_requires_running() -> None:
    request = _request()
    with pytest.raises(RuntimeError, match="status waiting"):
        request.append_output_token(5, now=1.5)


def test_should_stop_on_length_and_stop_token() -> None:
    request = _request(max_new_tokens=2, stop=(9,))
    request.mark_running()
    request.append_output_token(4, now=1.1)
    assert not request.should_stop
    request.append_output_token(9, now=1.2)
    assert request.should_stop

    length_limited = _request(max_new_tokens=1)
    length_limited.mark_running()
    length_limited.append_output_token(4, now=1.1)
    assert length_limited.should_stop


def test_timing_metrics() -> None:
    request = _request(max_new_tokens=4)
    request.mark_running()
    request.append_output_token(4, now=1.5)  # TTFT = 0.5s
    request.append_output_token(5, now=1.7)  # ITL 200ms
    request.append_output_token(6, now=1.9)  # ITL 200ms
    assert request.time_to_first_token_ms() == pytest.approx(500.0)
    assert request.inter_token_latencies_ms() == pytest.approx([200.0, 200.0])
    assert request.time_per_output_token_ms() == pytest.approx(200.0)
    request.mark_finished(FinishReason.LENGTH, now=2.0)
    assert request.e2e_latency_ms() == pytest.approx(1000.0)


def test_tpot_is_none_with_single_token() -> None:
    request = _request(max_new_tokens=1)
    request.mark_running()
    request.append_output_token(4, now=1.1)
    assert request.time_per_output_token_ms() is None
    assert request.e2e_latency_ms() is None  # not finished yet


def test_last_token_id_prefers_output() -> None:
    request = _request()
    assert request.last_token_id() == 3
    request.mark_running()
    request.append_output_token(7, now=1.2)
    assert request.last_token_id() == 7


def test_prompt_validation() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        Request("r", [], SamplingParams(max_new_tokens=1))
    with pytest.raises(TypeError, match="non-negative ints"):
        Request("r", [-1], SamplingParams(max_new_tokens=1))
    with pytest.raises(ValueError, match="request_id"):
        Request("", [1], SamplingParams(max_new_tokens=1))


def test_token_counters() -> None:
    request = _request()
    assert request.num_prompt_tokens == 3
    assert request.num_tokens == 3
    request.mark_running()
    request.append_output_token(1, now=1.1)
    assert request.num_output_tokens == 1
    assert request.num_tokens == 4
