from typing import Any

import pytest
from openai.types.responses import (
    Response,
    ResponseOutputMessage,
    ResponseReasoningTextDeltaEvent,
)
from openai.types.responses.response import IncompleteDetails

from fast_agent.llm.provider.openai.responses_repetition import ResponsesRepetitionMonitor
from fast_agent.llm.repetition import RepetitionDetected


def _delta(
    text: Any, *, channel: str = "reasoning_text", item: str = "item", part: int = 0
) -> dict[str, Any]:
    return {
        "type": f"response.{channel}.delta",
        "delta": text,
        "output_index": 2,
        "item_id": item,
        "content_index": part,
    }


def _length(*items: dict[str, Any]) -> dict[str, Any]:
    return {
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
        "output": list(items),
    }


@pytest.mark.parametrize(
    "neutral_event",
    [
        {"type": "response.usage"},
        {"type": "codex.response.metadata", "headers": {"x-test-header": "test"}},
    ],
)
def test_reasoning_uses_full_delta_count_and_existing_long_cycle_threshold(
    neutral_event: dict[str, Any],
) -> None:
    monitor = ResponsesRepetitionMonitor(structured=True)
    cycle = "!" + "a" * 255
    monitor.observe(
        ResponseReasoningTextDeltaEvent.model_validate({**_delta(cycle * 64), "sequence_number": 1})
    )
    monitor.observe(neutral_event)
    with pytest.raises(RepetitionDetected) as caught:
        monitor.observe(_delta(cycle * 64 + "tail"))
    match = caught.value
    assert (match.choice, match.period, match.offset, match.received) == (2, 256, 32768, 32772)


def test_identical_single_character_frames_are_appends() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    # Whitespace is detected just like any other code point.
    for _ in range(4095):
        monitor.observe(_delta("\n"))
    with pytest.raises(RepetitionDetected):
        monitor.observe(_delta("\n"))


@pytest.mark.parametrize(
    "boundary",
    [
        _delta("ab" * 1024, part=1),
        _delta("ab" * 1024, item="different"),
        _delta("ab" * 1024, channel="output_text"),
        _delta("ab" * 2048, channel="reasoning_summary_text"),
        _delta({"encrypted_content": "ab" * 2048}),
        {"type": "response.reasoning_text.delta", "delta": "ab" * 2048},
        {
            "type": "response.reasoning_text.done",
            "text": "ab" * 2048,
            "output_index": 2,
            "content_index": 0,
            "item_id": "item",
        },
    ],
)
def test_noncontiguous_or_opaque_content_cannot_extend_reasoning(
    boundary: dict[str, Any],
) -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.observe(_delta("ab" * 1024))
    monitor.observe(boundary)
    monitor.observe(_delta("ab" * 1024))
    monitor.finish(_length())
    assert not monitor.unsafe_replay


def test_summary_boundary_never_interrupts_even_with_pending_tail() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.observe(_delta("!" + "a" * 4096))
    monitor.observe(_delta("a" * 4096, channel="reasoning_summary_text"))
    monitor.finish(_length())
    assert monitor.stream_veto is None


def test_final_snapshots_are_not_fed_or_compared_as_deltas() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    reasoning = {
        "type": "reasoning",
        "content": [{"type": "reasoning_text", "text": "a" * 4096}],
        "summary": [{"type": "summary_text", "text": "b" * 4096}],
        "encrypted_content": "c" * 4096,
    }
    response = _length(reasoning)
    monitor.observe(_delta("a" * 2048))
    monitor.observe({"type": "response.output_item.done", "item": reasoning})
    monitor.observe({"type": "response.incomplete", "response": response})
    monitor.finish(response)
    assert monitor.stream_veto is None
    assert monitor.visible_match is None


@pytest.mark.parametrize("structured", [False, True])
def test_visible_repetition_is_diagnostic_only(structured: bool) -> None:
    monitor = ResponsesRepetitionMonitor(structured=structured)
    monitor.observe(_delta("!" + "ab" * 2048, channel="output_text"))
    monitor.observe(_delta("a" * 5000, channel="text", part=1))
    monitor.finish(_length())
    assert monitor.visible_match == (
        None if structured else {"choice": 2, "offset": 4097, "period": 2, "received": 4097}
    )
    assert monitor.stream_veto == "visible_content"
    assert not monitor.unsafe_replay


def test_pending_tail_is_checked_at_normal_completion() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.observe(_delta("!" + "a" * 4096))
    monitor.observe({"type": "response.done", "response": _length()})
    with pytest.raises(RepetitionDetected) as caught:
        monitor.finish(_length())
    assert caught.value.offset == 4097


@pytest.mark.parametrize(
    "event",
    [
        {"type": "response.web_search_call.in_progress"},
        {"type": "response.custom_tool_call_input.delta", "delta": "x"},
        {"type": "response.output_item.added", "item": {"type": "mcp_approval_request"}},
        {"type": "response.refusal.delta", "delta": ""},
        {"type": "error", "code": "provider_specific"},
        {
            "type": "response.incomplete",
            "response": {
                "status": "incomplete",
                "incomplete_details": {"reason": "content_filter"},
            },
        },
    ],
)
def test_unsafe_stream_event_preempts_pending_and_future_matches(event: dict[str, Any]) -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.observe(_delta("!" + "a" * 4096))
    monitor.observe(event)
    monitor.observe(_delta("b" * 8192))
    monitor.finish(_length())
    assert monitor.unsafe_replay
    assert monitor.stream_veto == "unsafe_replay"


def test_error_on_same_raw_event_preempts_detection() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.observe({**_delta("a" * 4096), "error": {"code": "provider_specific"}})
    monitor.finish(_length())
    assert monitor.unsafe_replay


def test_partial_visible_delta_veto_survives_a_final_response_without_text() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.observe(_delta(" ", channel="output_text"))
    monitor.finish(_length())
    assert monitor.stream_veto == "visible_content"


def test_empty_message_placeholder_and_hidden_reasoning_do_not_veto_length() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    item = {"type": "message", "content": [{"type": "output_text", "text": ""}]}
    monitor.observe({"type": "response.output_item.added", "item": item})
    # The caller, not the event monitor, validates the counts in the receipt.
    monitor.finish(
        {
            **_length(item),
            "usage": {"output_tokens": 65536, "output_tokens_details": {"reasoning_tokens": 65536}},
        }
    )
    assert monitor.stream_veto is None
    assert not monitor.unsafe_replay


@pytest.mark.parametrize(
    "item",
    [
        {"type": "function_call", "name": "test", "arguments": "{}"},
        {"type": "image_generation_call", "status": "in_progress"},
        {"type": "message", "content": [{"type": "refusal", "refusal": ""}]},
    ],
)
def test_openresponses_final_only_unsafe_output_preempts_pending_tail(item: dict[str, Any]) -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.observe(_delta("!" + "a" * 4096))
    monitor.finish(_length(item))
    assert monitor.unsafe_replay
    assert monitor.stream_veto == "unsafe_replay"


@pytest.mark.parametrize("output", [{}, {"output": None}], ids=["missing", "null"])
@pytest.mark.parametrize("raw_output_text", [{}, {"output_text": "partial"}])
def test_typed_sparse_response_preserves_raw_text_visibility(
    output: dict[str, Any], raw_output_text: dict[str, str]
) -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.observe({"type": "response.created", "response": Response.model_construct(**output)})
    response = Response.model_construct(
        status="incomplete",
        incomplete_details=IncompleteDetails(reason="max_output_tokens"),
        **output,
        **raw_output_text,
    )
    monitor.observe({"type": "response.incomplete", "response": response})
    monitor.finish(response)
    assert monitor.stream_veto == ("visible_content" if raw_output_text else None)
    assert not monitor.unsafe_replay


def test_typed_message_content_survives_terminal_snapshot_disagreement() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    message = ResponseOutputMessage.model_validate(
        {
            "type": "message",
            "id": "partial",
            "role": "assistant",
            "status": "incomplete",
            "content": [{"type": "output_text", "text": "partial", "annotations": []}],
        }
    )
    response = Response.model_construct(
        status="incomplete",
        incomplete_details=IncompleteDetails(reason="max_output_tokens"),
        output=[message],
    )
    monitor.observe({"type": "response.incomplete", "response": response})
    monitor.finish(_length())
    assert monitor.stream_veto == "visible_content"
    assert not monitor.unsafe_replay


def test_completed_response_is_not_a_length_candidate() -> None:
    monitor = ResponsesRepetitionMonitor(structured=False)
    monitor.finish({"status": "completed", "output": []})
    assert monitor.stream_veto == "not_max_output_tokens"
