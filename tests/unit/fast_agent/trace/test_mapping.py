"""Exercise live ATIF payloads through the released v2 SDK."""

import io
import json
from typing import Any

import atif
import pytest
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    TextContent,
    TextResourceContents,
)

from fast_agent.constants import (
    FAST_AGENT_RETRY,
    FAST_AGENT_USAGE,
    OPENAI_REASONING_ENCRYPTED,
    REASONING,
)
from fast_agent.llm.provider.openai.responses_websocket import ResponsesWebSocketError
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageReport,
    UsageSchema,
)
from fast_agent.trace.mapping import action_result, agent_step, media_observation, user_step
from fast_agent.types import LlmStopReason, PromptMessageExtended


def _fold(*payloads: dict[str, Any]):
    buf = io.BytesIO()
    with atif.EventWriter(buf, mode="w", auto_seq=True) as writer:
        for index, payload in enumerate(({"trajectory": {"agent": {"name": "test"}}}, *payloads)):
            writer.write(
                {
                    "type": "event",
                    "session_id": "session",
                    "trajectory_id": "trajectory",
                    "event": {
                        "event_id": str(index),
                        "timestamp": "2026-12-01T00:00:00Z",
                        **payload,
                    },
                }
            )
    assert not atif.validate(buf.getvalue())
    buf.seek(0)
    document = atif.consolidate(atif.iter_records(buf, unknown="error"))
    assert not atif.validate_document(document)
    return document.trajectories[0]


def _usage(prompt: PromptTokenUsage, completion: CompletionTokenUsage, cost: float | None = None):
    turn = TurnUsage(
        provider=Provider.RESPONSES,
        usage_schema=UsageSchema.OPENAI_RESPONSES,
        model="actual-model",
        prompt=prompt,
        completion=completion,
        cost_usd=cost,
        raw_usage={"private": "CANARY"},
    )
    report = UsageReport(provider_attempts=[turn])
    return TextContent(text=json.dumps(report.to_payload()))


def test_ordered_content_scoped_actions_and_out_of_order_receipts() -> None:
    image = ImageContent(data="YWJj", mime_type="image/png", meta={"private": "CANARY"})
    audio = AudioContent(data="eHl6", mime_type="audio/wav")
    user = user_step(
        PromptMessageExtended(
            role="user",
            content=[TextContent(text="look"), image, TextContent(text="listen"), audio],
            channels={REASONING: [TextContent(text="CANARY")]},
        )
    )
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(text="Checking")],
        channels={
            REASONING: [TextContent(text="summary")],
            OPENAI_REASONING_ENCRYPTED: [TextContent(text="CANARY")],
            FAST_AGENT_USAGE: [_usage(PromptTokenUsage(total=21), CompletionTokenUsage(total=5))],
        },
        tool_calls={
            "abc": CallToolRequest(
                params=CallToolRequestParams(
                    name="lookup",
                    arguments={"query": "color", "headers": {"Authorization": "CANARY"}},
                    request_state="CANARY",
                )
            ),
            "def": CallToolRequest(params=CallToolRequestParams(name="other")),
        },
        stop_reason=LlmStopReason.TOOL_USE,
    )
    step = agent_step(message, {"def": "scope:2", "abc": "scope:1"}, "requested-model")
    success = action_result(
        CallToolResult(
            content=[TextContent(text="result"), audio, image],
            structured_content={"color": "blue", "nested": [{"api_key": "CANARY"}]},
            meta={"private": "CANARY"},
        )
    )
    failure = action_result(
        CallToolResult(
            content=[TextContent(text="Exception: CANARY")],
            structured_content={"error": "CANARY"},
            is_error=True,
        ),
        exclude_tool_errors=True,
    )
    assert "CANARY" not in json.dumps([user, step, success, failure])
    session = _fold(
        {"step": user},
        {"step": step},
        {"action": {"action_id": "scope:2", **failure}},
        {"action": {"action_id": "scope:1", **success}},
    )
    question, response = session.steps
    assert [c.type for c in question.content] == ["text", "image", "text", "audio"]
    assert question.content[1].source.uri == "data:image/png;base64,YWJj"
    assert question.content[3].source.uri == "data:audio/wav;base64,eHl6"
    assert response.model.name == "actual-model"
    assert response.stop_reason == "tools"
    assert response.content[0].reasoning.summarized
    assert response.content[0].reasoning.text == "summary"
    assert response.content[1].text == "Checking"
    assert [c.action_id for c in response.content[2:]] == ["scope:1", "scope:2"]
    lookup, other = response.actions
    assert lookup.extensions["ai.fast-agent"]["provider_call_id"] == "abc"
    assert lookup.name == "lookup" and lookup.arguments["query"] == "color"
    assert [c.type for c in lookup.output] == ["text", "audio", "image", "data"]
    assert lookup.output[-1].data["color"] == "blue"
    assert other.errored and other.error.code == "tool_error" and not other.output


@pytest.mark.parametrize("invalid", ["aGVsbG9=", "YWJj====", "YWJj\n", "é", "YQ"])
def test_invalid_base64_drops_the_part_and_preserves_its_text_neighbor(invalid: str) -> None:
    step = user_step(
        PromptMessageExtended(
            role="user",
            content=[
                ImageContent(data=invalid, mime_type="image/png"),
                EmbeddedResource(
                    resource=TextResourceContents(
                        uri="file:///private",
                        text="an ordinary text resource",
                        mime_type="text/plain",
                    )
                ),
            ],
        )
    )
    assert step["content"] == [{"type": "text", "text": "an ordinary text resource"}]
    assert step["modified_fields"]["content"]["redactions"] == [
        {"strategy": "omitted", "reason": "other", "code": "malformed_media", "count": 1}
    ]


@pytest.mark.parametrize(
    ("block", "mime"),
    [
        (ImageContent(data="aGVsbG9=", mime_type="image/png"), "image/png"),
        (AudioContent(data="YWJj", mime_type="image/jpeg"), "image/jpeg"),
        (
            EmbeddedResource(resource=BlobResourceContents(uri="file:///private", blob="YWJj====")),
            "application/octet-stream",
        ),
        (
            EmbeddedResource(
                resource=BlobResourceContents(uri="file:///private", blob="YWJj", mime_type="")
            ),
            None,
        ),
    ],
)
def test_media_omitted_at_ingress_has_no_observed_fingerprint(
    block: AudioContent | ImageContent | EmbeddedResource, mime: str | None
) -> None:
    step = user_step(PromptMessageExtended(role="user", content=[block]))
    assert not step["content"]
    assert step["modified_fields"]["content"]["redactions"][0]["code"] == "malformed_media"
    assert media_observation(block) == {
        "source_kind": "inline",
        **({"mime_type": mime} if mime else {}),
    }


def test_direct_media_checks_mcp_family_and_keeps_safe_audio_parameters() -> None:
    result = action_result(
        CallToolResult(
            content=[
                AudioContent(
                    data="YWJj",
                    mime_type='Audio/L16; rate="24000"; channels=2; name=PRIVATE_CANARY',
                ),
                ImageContent(data="eHl6", mime_type="audio/l16"),
                AudioContent(data="eHl6", mime_type="image/png"),
            ]
        )
    )
    (audio,) = result["output"]
    assert audio["type"] == "audio"
    assert audio["source"]["media_type"] == "audio/l16"
    assert audio["extensions"]["ai.fast-agent"]["audio_parameters"] == {
        "rate": 24000,
        "channels": 2,
    }
    assert "PRIVATE_CANARY" not in json.dumps(result)
    assert "eHl6" not in json.dumps(result)
    assert result["modified_fields"]["output"]["redactions"] == [
        {"strategy": "omitted", "reason": "other", "code": "malformed_media", "count": 2}
    ]


def test_binary_resource_without_declared_mime_is_an_opaque_document() -> None:
    result = action_result(
        CallToolResult(
            content=[
                EmbeddedResource(resource=BlobResourceContents(uri="file:///private", blob="YQ=="))
            ]
        )
    )
    (document,) = result["output"]
    assert document["type"] == "document"
    assert document["source"]["media_type"] == "application/octet-stream"
    assert document["source"]["size_bytes"] == 1
    assert "private" not in json.dumps(document)


def test_charged_empty_attempts_are_not_merged_or_counted_as_transport_retries() -> None:
    empty = PromptMessageExtended(
        role="assistant",
        channels={
            FAST_AGENT_USAGE: [
                _usage(
                    PromptTokenUsage(total=100, cache_read=30, cache_write=20),
                    CompletionTokenUsage(total=10, reasoning=5),
                    cost=0,
                )
            ],
        },
    )
    response = PromptMessageExtended(
        role="assistant",
        content=[TextContent(text="done")],
        stop_reason=LlmStopReason.END_TURN,
        channels={
            FAST_AGENT_USAGE: [
                _usage(
                    PromptTokenUsage(total=150, cache_read=0, cache_write=0),
                    CompletionTokenUsage(total=20, reasoning=0),
                    cost=0.25,
                )
            ],
            FAST_AGENT_RETRY: [
                TextContent(
                    text=json.dumps(
                        {
                            "retries": [
                                {"reason": "empty_completion"},
                                {"reason": "provider_error", "error_message": "CANARY"},
                            ],
                        }
                    )
                )
            ],
        },
    )
    result = agent_step(response, {}, None)
    assert "CANARY" not in json.dumps(result)
    folded = _fold(
        {"step": user_step("start")}, {"step": agent_step(empty, {}, None)}, {"step": result}
    )
    _, first, last = folded.steps
    assert not first.content and first.metrics.cost_usd == 0
    assert last.metrics.retry_count == 1
    assert last.metrics.cost_source == "reported"
    totals = folded.trajectory.final_metrics
    assert totals.total_llm_calls == 2
    assert totals.total_input_tokens == 250
    assert totals.total_cache_read_tokens == 30
    assert totals.total_cache_write_tokens == 20
    assert totals.total_output_tokens == 30
    assert totals.total_reasoning_tokens == 5
    assert totals.total_cost_usd == 0.25


def test_unusable_subsets_are_quarantined_without_inventing_totals() -> None:
    message = PromptMessageExtended(
        role="assistant",
        channels={
            FAST_AGENT_USAGE: [
                _usage(
                    PromptTokenUsage(total=100, cache_read=80, cache_write=70),
                    CompletionTokenUsage(reasoning=5),
                )
            ],
        },
    )
    result = agent_step(message, {}, None)
    metrics = _fold({"step": result}).steps[0].metrics
    assert metrics.input_tokens == 100 and metrics.output_tokens is None
    assert (
        metrics.cache_write_tokens is metrics.cache_read_tokens is metrics.reasoning_tokens is None
    )
    assert metrics.cost_usd is metrics.cost_source is None
    excluded = metrics.extensions["ai.fast-agent"]["excluded_subsets"]
    assert excluded["cache"]["cache_read_tokens"] == 80
    assert excluded["cache"]["cache_write_tokens"] == 70
    assert excluded["reasoning"]["reasoning_tokens"] == 5


@pytest.mark.parametrize(
    "reason", [LlmStopReason.ERROR, LlmStopReason.SAFETY, LlmStopReason.TIMEOUT]
)
def test_model_failures_do_not_expose_exception_or_invent_usage(reason: LlmStopReason) -> None:
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(text="Exception: CANARY")],
        channels={REASONING: [TextContent(text="CANARY")]},
        stop_reason=reason,
    )
    result = agent_step(message, {}, "fallback-model")
    assert "CANARY" not in json.dumps(result)
    step = _fold({"step": result}).steps[0]
    assert step.error and not step.content
    assert step.model.name == "fallback-model" and step.metrics is None

    [redaction] = step.modified_fields["content"].redactions
    assert redaction.strategy == "omitted" and redaction.reason == "policy"
    assert redaction.count == 2  # Assistant text and visible reasoning.


@pytest.mark.parametrize("status,code", [(413, "request_too_large"), (429, "provider_error")])
def test_websocket_failure_uses_provider_status_without_redacting_empty_reply(
    status: int, code: str
) -> None:
    message = PromptMessageExtended(role="assistant", content=[TextContent(text="")])
    result = agent_step(message, {}, None, failure=ResponsesWebSocketError("CANARY", status=status))
    assert "CANARY" not in json.dumps(result)
    step = _fold({"step": result}).steps[0]
    assert step.error.code == code
    assert not step.modified_fields
