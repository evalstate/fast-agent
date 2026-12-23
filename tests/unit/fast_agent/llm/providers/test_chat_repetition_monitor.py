"""Chat repetition checks at the raw provider boundary."""

from typing import Any

import pytest
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from fast_agent.llm.provider.openai.chat_repetition import ChatRepetitionMonitor
from fast_agent.llm.repetition import RepetitionDetected, RepetitionGuard


def _delta(**payload: Any) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": payload}]}


def test_sdk_delta_aliases_are_one_verbatim_append_even_for_structured_requests() -> None:
    monitor = ChatRepetitionMonitor(structured=True)
    half = " 🐾" * 1024
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test",
            **_delta(reasoning=" ", reasoning_content=half, reasoning_text=half),
        }
    )
    monitor.observe(chunk)
    monitor.observe({"choices": [], "usage": {"completion_tokens": 5}})
    monitor.observe(_delta(reasoning="", content="", tool_calls=[]))
    monitor.observe({"choices": [{"index": 0, "message": {"reasoning": half * 2}}]})
    with pytest.raises(RepetitionDetected) as caught:
        monitor.observe(chunk)
    hit = caught.value
    assert (hit.choice, hit.period, hit.offset, hit.received) == (0, 2, 4096, 4096)


def test_long_cycles_only_apply_to_contiguous_reasoning() -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    half = ("!" + "a" * 255) * 64
    monitor.observe(_delta(reasoning=half))
    monitor.observe(_delta(content=half * 2))
    monitor.observe(_delta(reasoning=half))
    assert monitor.visible_match is None
    with pytest.raises(RepetitionDetected) as caught:
        monitor.observe(_delta(reasoning_content=half))
    assert (caught.value.period, caught.value.offset) == (256, 32768)


def test_long_cycle_metadata_reports_required_span_not_buffer_capacity() -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    pattern = "!" + "a" * 2047
    monitor.observe(_delta(reasoning=pattern * 23))
    with pytest.raises(RepetitionDetected) as caught:
        monitor.observe(_delta(reasoning=pattern + "tail"))
    guard = RepetitionGuard(max_replacements=3, structured=False)
    meta = guard.metadata("request", 1, failure=caught.value)
    assert (meta["period"], meta["window"], meta["offset"], meta["received"]) == (
        2048,
        49152,
        49152,
        49156,
    )


def test_repeated_single_character_deltas_are_not_snapshots() -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    chunk = _delta(reasoning="\n")
    for _ in range(4095):
        monitor.observe(chunk)
    with pytest.raises(RepetitionDetected):
        monitor.observe(chunk)


def test_interleaved_choices_remain_independent_and_count_whole_frame() -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    first = {"index": 3, "delta": {"reasoning": "ab" * 1024}}
    other = {"index": 8, "delta": {"reasoning": "ab" * 1024}}
    monitor.observe({"choices": [first, other]})
    with pytest.raises(RepetitionDetected) as caught:
        monitor.observe(
            {
                "choices": [
                    {"index": 3, "delta": {"content": "answer"}},
                    {"index": 8, "delta": {"reasoning": "ab" * 2000}},
                ]
            }
        )
    hit = caught.value
    assert (hit.choice, hit.period, hit.offset, hit.received) == (8, 2, 4096, 6048)


@pytest.mark.parametrize("structured", [True, False])
def test_only_first_visible_match_is_recorded_and_never_enforced(structured: bool) -> None:
    monitor = ChatRepetitionMonitor(structured=structured)
    monitor.observe(_delta(content="!" + "ab" * 2048))
    monitor.observe(_delta(reasoning="next"))
    monitor.observe(_delta(content="a" * 5000))
    monitor.finish()
    assert monitor.visible_match == (
        None if structured else {"choice": 0, "offset": 4097, "period": 2, "received": 4097}
    )


@pytest.mark.parametrize(
    "boundary",
    [
        {"content": "a" * 4096},
        {"content": [{"type": "text", "text": "a" * 4096}]},
        {"tool_calls": [{"function": {"arguments": "a" * 4096}}]},
        {"function_call": {"arguments": "a" * 4096}},
        {"reasoning": {"encrypted": "a" * 4096}},
        {"reasoning_content": ["a" * 4096]},
        {"audio": {"data": "a" * 4096}},
    ],
)
def test_no_join_across_other_content_or_opaque_objects(boundary: dict[str, Any]) -> None:
    monitor = ChatRepetitionMonitor(structured=True)
    monitor.observe(_delta(reasoning="a" * 2048))
    monitor.observe(_delta(**boundary))
    monitor.observe(_delta(reasoning="a" * 2048))
    monitor.finish()
    assert monitor.visible_match is None


@pytest.mark.parametrize(
    "end",
    [
        _delta(tool_calls=[{"index": 0}]),
        _delta(content="answer"),
        {"choices": [{"index": 0, "finish_reason": "length"}]},
        None,
    ],
)
def test_off_stride_tail_is_checked_at_normal_boundaries(end: dict[str, Any] | None) -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    monitor.observe(_delta(reasoning_text="!" + "a" * 4096))
    with pytest.raises(RepetitionDetected) as caught:
        if end is None:
            monitor.finish()
        else:
            monitor.observe(end)
    assert caught.value.offset == 4097


@pytest.mark.parametrize(
    "veto",
    [
        {"delta": {"refusal": "no"}},
        {"message": {"refusal": "no"}},
        {"finish_reason": "content_filter"},
        {"finish_reason": "sensitive"},
        {"finish_reason": "error"},
        {"error": {"code": 400}},
    ],
)
def test_whole_frame_and_later_eof_respect_refusal_or_error(veto: dict[str, Any]) -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    monitor.observe(_delta(reasoning="!" + "a" * 4096))
    monitor.observe(
        {"choices": [{"index": 0, "delta": {"reasoning": "a" * 128}}, {"index": 1, **veto}]}
    )
    monitor.observe(_delta(reasoning="a" * 4096))
    monitor.finish()


def test_chunk_error_takes_priority() -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    monitor.observe({**_delta(reasoning="a" * 4096), "error_message": "failed"})
    monitor.finish()


def test_nonstream_message_never_extends_a_streamed_prefix() -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    monitor.observe(_delta(reasoning="a" * 2048))
    monitor.observe(
        {"choices": [{"index": 0, "message": {"reasoning": "a" * 2048}}]}, streaming=False
    )
    monitor.finish()


def test_sdk_nonstream_message_checked_once_including_tail() -> None:
    monitor = ChatRepetitionMonitor(structured=False)
    response = ChatCompletion.model_validate(
        {
            "id": "test",
            "object": "chat.completion",
            "created": 0,
            "model": "test",
            "choices": [
                {
                    "index": 2,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "reasoning_content": "!" + "a" * 4096},
                }
            ],
        }
    )
    with pytest.raises(RepetitionDetected) as caught:
        monitor.observe(response, streaming=False)
    assert (caught.value.choice, caught.value.offset) == (2, 4097)
