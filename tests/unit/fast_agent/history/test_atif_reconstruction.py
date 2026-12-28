"""Synthetic audit coverage: no provider calls or historical artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ImageContent,
    TextContent,
)

from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_PENDING_MEDIA_ATTACHMENTS,
    FAST_AGENT_PTC_CALLS,
    FAST_AGENT_TOOL_MEDIA_MESSAGE,
    FAST_AGENT_USAGE,
    REASONING,
)
from fast_agent.history.atif_reconstruction import (
    COMPACTION_BOUNDARY,
    HistoryReconstructionError,
    is_export_marker,
    reconcile_transient,
    reconstruct_history,
)
from fast_agent.history.compaction import build_summary_message
from fast_agent.mcp.prompt_serialization import from_json, save_messages, to_json_bytes
from fast_agent.mcp.tool_result_metadata import (
    ProcessPreviewResult,
    set_tool_result_media_preview,
    set_url_elicitation_required_payload,
)
from fast_agent.mcp.url_elicitation_required import (
    URLElicitationDisplayItem,
    URLElicitationRequiredDisplayPayload,
)
from fast_agent.ptc.transcript import SandboxResult, session_transcript_metadata
from fast_agent.session.trace_export_atif import (
    AtifRunSource,
    build_atif_trajectory,
    live_export_history,
)
from fast_agent.types import PromptMessageExtended

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.atif_models import AtifStep

BASE = datetime(2026, 9, 28, 12, tzinfo=timezone.utc)


def _message(index: int, *, template: bool = False) -> PromptMessageExtended:
    return PromptMessageExtended(
        role="user",
        content=[TextContent(type="text", text=f"message {index}")],
        timestamp=BASE + timedelta(seconds=index),
        is_template=template,
    )


def _exchange(index: int) -> list[PromptMessageExtended]:
    call_id = f"call-{index}"
    return [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text=f"request {index}")],
            timestamp=BASE + timedelta(seconds=index),
            tool_calls={
                call_id: CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="shell", arguments={"command": f"echo {index}"}
                    ),
                )
            },
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            timestamp=BASE + timedelta(seconds=index, microseconds=1),
            tool_results={
                call_id: CallToolResult(
                    content=[TextContent(type="text", text=f"output {index}\n")],
                    is_error=False,
                )
            },
        ),
    ]


def _checkpoint(
    directory: Path,
    history: list[PromptMessageExtended],
    *,
    templates: int = 0,
    tail: int = 1,
    prompt: range = range(0),
    serial: int = 1,
    linked: bool = True,
) -> list[PromptMessageExtended]:
    stamp = BASE + timedelta(minutes=serial)
    path = directory / f"compacted_{stamp:%Y%m%d-%H%M%S}_agent.json"
    save_messages(history, str(path))
    summary = build_summary_message(
        f"summary {serial}",
        prompt_text="summarize",
        instructions=None,
        messages_compacted=len(history) - templates - tail,
        tokens_before=100,
        context_window=200,
        model="test",
        archive_metadata=(
            {
                "archive_file": path.name,
                "archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "template_messages": templates,
                "retained_messages": tail + len(prompt),
            }
            if linked
            else None
        ),
    )
    assert summary.channels is not None
    block = summary.channels[FAST_AGENT_COMPACTION_CHANNEL][0]
    assert isinstance(block, TextContent)
    metadata = json.loads(block.text)
    metadata["compacted_at"] = stamp.isoformat()
    if prompt:
        metadata.update(retained_prompt_index=prompt.start, retained_prompt_messages=len(prompt))
    block.text = json.dumps(metadata)
    retained = history[prompt.start : prompt.stop] + (history[-tail:] if tail else [])
    return history[:templates] + [summary] + retained


def _originals(history: list[PromptMessageExtended]) -> list[PromptMessageExtended]:
    return [m for m in history if not is_export_marker(m)]


def _trajectory(
    history: list[PromptMessageExtended], directory: Path, *, system_prompt: str | None = None
):
    return build_atif_trajectory(
        AtifRunSource(
            session_id="test",
            agent_name="agent",
            model_name="test",
            provider="test",
            history=history,
            message_timestamps=tuple(m.timestamp for m in history),
            parent_session_dir=directory,
            system_prompt=system_prompt,
        )
    )


@pytest.mark.parametrize("linked", [True, False])
def test_exact_messages_and_results_across_repeated_compaction(tmp_path: Path, linked: bool):
    template = _message(0, template=True)
    repeated = _message(1)
    # Identical legitimate messages must survive; there is no global deduplication.
    first = [template, repeated, repeated.model_copy(deep=True), *_exchange(2), _message(3)]
    current = _checkpoint(tmp_path, first, templates=1, linked=linked)
    second = [*current, *_exchange(4), _message(5)]
    current = _checkpoint(tmp_path, second, templates=1, serial=2, linked=linked)
    final = [*current, *_exchange(6)]
    restored = reconstruct_history(final, tmp_path, "agent")
    assert _originals(restored) == first + _exchange(4) + [_message(5)] + _exchange(6)
    assert sum(COMPACTION_BOUNDARY in (m.channels or {}) for m in restored) == 2
    # Pure, repeatable recovery; original snapshots and final state stay unchanged.
    assert reconstruct_history(final, tmp_path, "agent") == restored
    trajectory = _trajectory(final, tmp_path)
    originals = [
        step for step in trajectory.steps if step.source != "system" and not step.is_copied_context
    ]
    calls = [call for step in originals for call in step.tool_calls or []]
    assert [call.tool_call_id for call in calls] == ["call-2", "call-4", "call-6"]
    outputs = [
        result.content
        for step in originals
        if step.observation
        for result in step.observation.results
    ]
    assert outputs == ["output 2\n", "output 4\n", "output 6\n"]
    boundaries = [step for step in trajectory.steps if (step.extra or {}).get("context_management")]
    assert len(boundaries) == 2
    assert all(step.source == "system" and step.metrics is None for step in boundaries)
    assert all(step.llm_call_count is None for step in boundaries)
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["llm_usage_expected_call_count"] == 3
    assert trajectory.final_metrics.extra["summary_compaction_usage_complete"] is False


def _sandbox_exchange(index: int = 2) -> list[PromptMessageExtended]:
    request, response = _exchange(index)
    result = SandboxResult(
        content=[TextContent(type="text", text="output")],
        section_lengths=(6,),
        structured_content={"count": 1},
        meta={
            FAST_AGENT_PTC_CALLS: [
                {"id": "child", "tool": "read", "status": "ok", "arguments": None}
            ]
        },
    )
    result.remember([("child", "display only", None)])
    set_tool_result_media_preview(
        result, [ImageContent(type="image", data="abcd", mime_type="image/png")]
    )
    response.tool_results = {f"call-{index}": result}
    return [request, response]


@pytest.mark.parametrize("linked", [True, False])
def test_sandbox_live_and_rehydrated_across_compactions(tmp_path: Path, linked: bool):
    first = _checkpoint(tmp_path, [_message(0), _message(1)], linked=linked)
    exchange = _sandbox_exchange()
    current = _checkpoint(tmp_path, first + exchange, serial=2, tail=2, linked=linked)
    saved = to_json_bytes(current, metadata=session_transcript_metadata(current))
    rehydrated = from_json(saved.decode())
    fork_archives: dict[str, bytes] = {}
    restored = reconstruct_history(
        rehydrated, tmp_path, "agent", on_verified_archive=fork_archives.__setitem__
    )
    assert fork_archives == {p.name: p.read_bytes() for p in tmp_path.glob("compacted_*.json")}
    originals = _originals(restored)
    assert originals == [_message(0), _message(1), *from_json(to_json_bytes(exchange).decode())]
    assert originals[-1] != exchange[-1]  # Global equality stays strict.

    transient = [exchange[0], exchange[1].model_copy(update={"timestamp": None}), _message(125)]
    for history in (current, rehydrated):
        before = [m.model_copy(deep=True) for m in history]
        live = live_export_history(history, transient, tmp_path, "agent")
        assert _originals(live) == [*originals, _message(125)]
        trajectory = _trajectory(history, tmp_path)
        results = [
            r
            for step in trajectory.steps
            if step.source != "system" and step.observation and not step.is_copied_context
            for r in step.observation.results
        ]
        assert [r.source_call_id for r in results] == ["call-2"]
        assert results[0].extra
        child = results[0].extra["ptc_calls"][0]
        assert child["id"] == "child"
        assert child["arguments"] is None
        assert history == before
        assert history[-1].tool_results
        result = history[-1].tool_results["call-2"]
        assert isinstance(result, SandboxResult)
        assert result.transcript["child"].text == "display only"
        assert result.section_lengths == (6,)
    assert transient[1].timestamp is None


def test_wrapped_transient_overlap_must_be_unique():
    live = _sandbox_exchange()
    persisted = from_json(to_json_bytes(live).decode())
    with pytest.raises(HistoryReconstructionError, match="unique"):
        reconcile_transient([*persisted, *live], live)
    with pytest.raises(HistoryReconstructionError, match="unique"):
        reconcile_transient(persisted, [live[1].model_copy(update={"timestamp": None})])


def test_process_template_and_typed_metadata_match_only_persisted_values(tmp_path: Path):
    template, response = _exchange(1)
    template.is_template = response.is_template = True
    response.tool_results = {"call-1": ProcessPreviewResult(content=[])}
    request, reply = _exchange(3)
    assert reply.tool_results
    result = reply.tool_results["call-3"]
    item = URLElicitationDisplayItem("login", "https://example.org", "id")
    set_url_elicitation_required_payload(
        result, URLElicitationRequiredDisplayPayload("server", "tools/call", [item], [])
    )
    image = ImageContent(type="image", data="abcd", mime_type="image/png")
    set_tool_result_media_preview(result, [image])
    archived = [template, response, _message(2), request, reply]
    current = _checkpoint(tmp_path, archived, templates=2, tail=2)
    restored = live_export_history(current, archived, tmp_path, "agent")
    assert _originals(restored) == from_json(to_json_bytes(archived).decode())
    item.elicitation_id = "other"
    with pytest.raises(HistoryReconstructionError, match="does not match"):
        reconstruct_history(current, tmp_path, "agent")
    item.elicitation_id = "id"
    image.data = "different"
    with pytest.raises(HistoryReconstructionError, match="does not match"):
        reconstruct_history(current, tmp_path, "agent")

    # The very same image type under an unrelated key is not a known projection.
    assert result.meta
    result.meta["unrelated"] = [image]
    current = _checkpoint(tmp_path, archived, templates=2, tail=2)
    with pytest.raises(HistoryReconstructionError, match="does not match"):
        reconstruct_history(current, tmp_path, "agent")


@pytest.mark.parametrize(
    "change",
    [
        "id",
        "content",
        "structured",
        "error",
        "result_type",
        "meta",
        "missing_null",
        "extra",
        "unknown",
        "timestamp",
        "order",
        "short",
    ],
)
def test_wrapped_result_conflicts_fail_closed(tmp_path: Path, change: str):
    exchange = _sandbox_exchange()
    current = _checkpoint(tmp_path, [_message(0), *exchange], tail=2)
    persisted = from_json(to_json_bytes(exchange).decode())
    reply = current[-1]
    assert reply.tool_results
    result = reply.tool_results["call-2"]
    assert isinstance(result, SandboxResult) and result.meta
    if change == "id":
        reply.tool_results = {"other": result}
    elif change == "content":
        result.content = [TextContent(type="text", text="different")]
    elif change == "structured":
        result.structured_content = {"count": 2}
    elif change == "error":
        result.is_error = True
    elif change == "result_type":
        result.result_type = "input_required"
    elif change == "meta":
        result.meta[FAST_AGENT_PTC_CALLS][0]["id"] = "different"
    elif change == "missing_null":
        result.meta[FAST_AGENT_PTC_CALLS][0].pop("arguments")
    elif change == "extra":
        reply.tool_results["call-2"] = result.model_copy(update={"future_field": "keep"})
    elif change == "unknown":

        class UnknownResult(SandboxResult):
            pass

        reply.tool_results["call-2"] = UnknownResult(**dict(result))
    elif change == "timestamp":
        reply.timestamp = BASE
    elif change == "order":
        current[1:] = reversed(current[1:])
    else:
        current.pop()
    with pytest.raises(HistoryReconstructionError, match="does not match"):
        reconstruct_history(current, tmp_path, "agent")
    if change != "short":  # A shorter transient is valid containment.
        with pytest.raises(HistoryReconstructionError, match="unique"):
            reconcile_transient(
                [*persisted, _message(3)], current[1:], allow_missing_input_timestamps=True
            )


def test_linked_summary_only_and_extra_transient_evidence(tmp_path: Path):
    archived = [_message(0), *_exchange(1)]
    current = _checkpoint(tmp_path, archived, tail=0)
    transient = [*archived, *_exchange(2)]
    restored = live_export_history(current, transient, tmp_path, "agent")
    assert _originals(restored) == transient
    assert COMPACTION_BOUNDARY in (restored[-1].channels or {})
    later = _message(120)
    restored_later = live_export_history(current, archived + [later], tmp_path, "agent")
    assert restored_later[-1] == later
    assert COMPACTION_BOUNDARY in (restored_later[-2].channels or {})
    assert live_export_history(current, archived, tmp_path, "agent") == reconstruct_history(
        current, tmp_path, "agent"
    )


def test_transient_tail_extends_current_without_repeating_persisted_results(tmp_path: Path):
    archived = [_message(0), *_exchange(1), _message(2)]
    current = _checkpoint(tmp_path, archived) + _exchange(3)
    transient = [_message(2), *_exchange(3), *_exchange(4)]
    restored = live_export_history(current, transient, tmp_path, "agent")
    assert _originals(restored) == archived + _exchange(3) + _exchange(4)
    assert live_export_history([], transient, None, "agent") == transient


@pytest.mark.parametrize(
    "conflict",
    [
        "unknown_input",
        "duplicate_overlap",
        "missing_prefix",
        "earlier_result",
        "duplicate_prefix",
        "reversed_prefix",
        "known_timestamp",
        "suffix",
    ],
)
def test_live_transient_alignment_rejects_conflicting_evidence(tmp_path: Path, conflict: str):
    archived = [_message(0), *_exchange(1)]
    if conflict == "duplicate_overlap":
        archived.extend(_exchange(1))
    current = _checkpoint(tmp_path, archived, tail=0) + _exchange(2)
    raw_input = _message(0).model_copy(update={"timestamp": None})
    transient = [raw_input, *_exchange(1), *_exchange(2)]
    if conflict == "unknown_input":
        transient = [_message(99)]
    elif conflict == "duplicate_overlap":
        transient = _exchange(1)
    elif conflict == "missing_prefix":
        transient = [raw_input, *_exchange(99), *_exchange(2)]
    elif conflict == "earlier_result":
        transient[2].content = [TextContent(type="text", text="conflicting result")]
    elif conflict == "duplicate_prefix":
        transient = [raw_input, *_exchange(1), *_exchange(1), *_exchange(2)]
    elif conflict == "reversed_prefix":
        transient = [raw_input, *_exchange(2), *_exchange(1)]
    elif conflict == "known_timestamp":
        transient[0].timestamp = BASE + timedelta(days=1)
    else:
        transient[-1].content = [TextContent(type="text", text="conflicting result")]
    with pytest.raises(HistoryReconstructionError, match="unique"):
        live_export_history(current, transient, tmp_path, "agent")


@pytest.mark.parametrize("raw_input", [False, True])
def test_live_transient_alignment_preserves_repeated_trailing_exchange(
    tmp_path: Path, raw_input: bool
):
    archived = [_message(0), *_exchange(1)]
    current = _checkpoint(tmp_path, archived, tail=0) + _exchange(2)
    transient = [*archived, *_exchange(2), *_exchange(1)]
    if raw_input:
        transient[0] = transient[0].model_copy(update={"timestamp": None})
    restored = live_export_history(current, transient, tmp_path, "agent")
    assert _originals(restored) == [*archived, *_exchange(2), *_exchange(1)]
    assert transient[0].timestamp == (None if raw_input else archived[0].timestamp)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize("sandbox", [False, True])
def test_live_media_alignment_preserves_verified_context(
    tmp_path: Path, raw: bool, conflict: bool, sandbox: bool
):
    media = PromptMessageExtended(
        role="user",
        content=[ImageContent(type="image", data="abcd", mime_type="image/png")],
        channels={
            FAST_AGENT_TOOL_MEDIA_MESSAGE: [
                TextContent(type="text", text="Tool media continuation")
            ]
        },
        timestamp=BASE + timedelta(seconds=1, microseconds=2),
    )
    exchange = _sandbox_exchange(1) if sandbox else _exchange(1)
    archived = [_message(0), *exchange, media]
    current = _checkpoint(tmp_path, archived, tail=0) + _exchange(2)
    transient = [message.model_copy(deep=True) for message in [*archived, *_exchange(2)]]
    if conflict:
        transient[3].content = [ImageContent(type="image", data="different", mime_type="image/png")]
    if raw:
        continuation = transient.pop(3)
        transient[2].channels = {FAST_AGENT_PENDING_MEDIA_ATTACHMENTS: continuation.content}
        for message in transient:
            if message.role == "user":
                message.timestamp = None
    before = [message.model_copy(deep=True) for message in transient]
    if conflict:
        with pytest.raises(HistoryReconstructionError, match="unique"):
            live_export_history(current, transient, tmp_path, "agent")
    else:
        restored = live_export_history(current, transient, tmp_path, "agent")
        persisted = from_json(to_json_bytes(archived).decode())
        assert _originals(restored) == [*persisted, *_exchange(2)]
    assert transient == before


def test_transient_conflicts_and_ambiguous_repeated_messages_fail():
    same = _message(1)
    with pytest.raises(HistoryReconstructionError, match="unique"):
        reconcile_transient([same, same], [same])
    with pytest.raises(HistoryReconstructionError, match="unique"):
        reconcile_transient([same], [_message(2)])


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "malformed",
        "invalid_message",
        "digest",
        "tail",
        "count",
        "path",
        "disabled",
        "summary_metadata",
    ],
)
def test_unverifiable_archive_fails_without_writing_output(tmp_path: Path, damage: str):
    current = _checkpoint(tmp_path, [_message(0), *_exchange(1), _message(2)])
    path = next(tmp_path.glob("compacted_*.json"))
    summary = current[0]
    assert summary.channels is not None
    block = summary.channels[FAST_AGENT_COMPACTION_CHANNEL][0]
    assert isinstance(block, TextContent)
    metadata = json.loads(block.text)
    if damage == "missing":
        path.unlink()
    elif damage == "malformed":
        path.write_text("{")
    elif damage == "invalid_message":
        path.write_text('{"messages": [{"role": "invalid", "content": []}]}')
    elif damage == "digest":
        path.write_text(path.read_text() + " ")
    elif damage == "tail":
        current[-1] = _message(99)
    elif damage == "count":
        metadata["retained_messages"] = 100
    elif damage == "path":
        metadata["archive_file"] = "../outside.json"
    elif damage == "disabled":
        metadata["archive_file"] = None
    if damage in {"malformed", "invalid_message"}:
        metadata["archive_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    block.text = "not json" if damage == "summary_metadata" else json.dumps(metadata)
    with pytest.raises(HistoryReconstructionError):
        _trajectory(current, tmp_path)


def test_legacy_requires_unique_timestamped_positive_overlap(tmp_path: Path):
    archived = [_message(0), *_exchange(1), _message(2)]
    current = _checkpoint(tmp_path, archived, linked=False)
    path = next(tmp_path.glob("compacted_*.json"))
    duplicate = path.with_name(path.stem.replace("_agent", "_duplicate_agent") + ".json")
    duplicate.write_bytes(path.read_bytes())
    with pytest.raises(HistoryReconstructionError, match="ambiguous"):
        reconstruct_history(current, tmp_path, "agent")
    duplicate.unlink()
    current = _checkpoint(tmp_path, archived, linked=False, tail=0)
    with pytest.raises(HistoryReconstructionError):
        reconstruct_history(current, tmp_path, "agent")
    current = _checkpoint(tmp_path, archived, linked=False)
    archived[0].timestamp = None
    save_messages(archived, str(path))
    with pytest.raises(HistoryReconstructionError):
        reconstruct_history(current, tmp_path, "agent")


def test_full_export_without_archive_directory_is_explicit_error(tmp_path: Path):
    current = _checkpoint(tmp_path, [_message(0), _message(1)])
    with pytest.raises(HistoryReconstructionError, match="requires"):
        reconstruct_history(current, None, "agent")


def _spec_context(trajectory, step_id: int) -> list[object]:
    """Model context for a step, per the ATIF v1.7 normative replace-boundary rule."""
    prior = [step for step in trajectory.steps if step.step_id < step_id]
    replace_boundaries = [
        index
        for index, step in enumerate(prior)
        if ((step.extra or {}).get("context_management") or {}).get("boundary") == "replace"
    ]
    if not replace_boundaries:
        return [step.message for step in prior]
    boundary = prior[replace_boundaries[-1]]
    assert boundary.observation is not None
    return [
        *(result.content for result in boundary.observation.results),
        *(step.message for step in prior[replace_boundaries[-1] + 1 :]),
    ]


def _context_management(step: AtifStep) -> dict[str, Any]:
    management = (step.extra or {})["context_management"]
    assert isinstance(management, dict)
    return management


def _with_summary_call(messages: list[PromptMessageExtended]) -> list[PromptMessageExtended]:
    usage = {
        "schema": "fast-agent.usage/v2",
        "provider_attempts": [
            {
                "provider": "openai",
                "usage_schema": "openai-chat",
                "model": "summarizer",
                "prompt": {"total": 100, "cache_read": 0},
                "completion": {"total": 20},
                "tool_calls": 0,
                "cost_usd": 0.01,
            }
        ],
    }
    response = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="generated summary")],
        channels={FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage))]},
    )
    summary = next(m for m in messages if FAST_AGENT_COMPACTION_CHANNEL in (m.channels or {}))
    assert summary.channels is not None
    block = summary.channels[FAST_AGENT_COMPACTION_CHANNEL][0]
    assert isinstance(block, TextContent)
    metadata = json.loads(block.text)
    metadata["summary_request"] = "summarize"
    metadata["summary_response"] = response.model_dump(mode="json", exclude_none=True)
    block.text = json.dumps(metadata)
    return messages


@pytest.mark.parametrize("linked", [True, False])
def test_mid_turn_prompt_is_both_summarized_and_retained_across_compactions(
    tmp_path: Path, linked: bool
):
    prompt = _message(1)
    archived = [
        _message(0, template=True),
        prompt,
        *_exchange(2),
        _message(3).model_copy(update={"role": "assistant"}),
        prompt.model_copy(deep=True),  # Identical input, different source step.
        _message(4),
        *_exchange(5),
        *_exchange(6),
        _exchange(7)[0],
    ]
    first = _with_summary_call(
        _checkpoint(tmp_path, archived, templates=1, prompt=range(5, 7), tail=3, linked=linked)
    )
    # The pending call finishes, then the same loop compacts again with another call open.
    second = [*first, _exchange(7)[1], _exchange(8)[0]]
    current = _with_summary_call(
        _checkpoint(
            tmp_path, second, templates=1, prompt=range(2, 4), tail=3, serial=2, linked=linked
        )
    )
    trajectory = _trajectory(current, tmp_path, system_prompt="system prompt")

    steps = {s.step_id: s for s in trajectory.steps}
    first_boundary, second_boundary = [
        _context_management(s) for s in steps.values() if (s.extra or {}).get("context_management")
    ]
    first_summary, second_summary = trajectory.subagent_trajectories or []
    assert first_summary.extra and second_summary.extra
    assert first_summary.extra["input_step_ids"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert first_boundary["retained_step_ids"] == [1, 2, 6, 7, 9, 10]
    assert first_boundary["removed_step_ids"] == [3, 4, 5, 8]
    # The second summarizer sees the copied system/template, first summary, and copied turn.
    assert second_summary.extra["input_step_ids"] == [12, 13, 11, 14, 15, 16]
    assert second_boundary["retained_step_ids"] == [12, 13, 14, 15, 17, 18]
    assert second_boundary["removed_step_ids"] == [11, 16]
    for boundary in (first_boundary, second_boundary):
        copies = [steps[i] for i in boundary["copied_step_ids"]]
        retained = boundary["retained_step_ids"]
        assert [(s.extra or {})["copied_from_step_id"] for s in copies] == retained
        assert [s.message for s in copies] == [steps[i].message for i in retained]
        assert copies[-2].observation == steps[retained[-2]].observation is not None
    assert trajectory.steps[-1].observation is None


@pytest.mark.parametrize("index", [0, 2, 3, 4, 8])
def test_retained_prompt_must_be_user_input_inside_compacted_region(tmp_path: Path, index: int):
    archived = [_message(0, template=True), _message(1), *_exchange(2), _message(3)]
    current = _checkpoint(tmp_path, archived, templates=1, prompt=range(index, index + 1))
    with pytest.raises(HistoryReconstructionError, match="retained prompt"):
        reconstruct_history(current, tmp_path, "agent")


def test_replace_boundary_carries_model_visible_context(tmp_path: Path):
    first = [_message(0, template=True), _message(1), *_exchange(2), _message(3), *_exchange(4)]
    current = _checkpoint(tmp_path, first, templates=1, tail=3)
    second = [*current, _message(20), *_exchange(21), _message(22), *_exchange(23)]
    current = _checkpoint(tmp_path, second, templates=1, tail=3, serial=2)
    final = [*current, _message(40)]
    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id="test",
            agent_name="agent",
            model_name="test",
            provider="test",
            history=final,
            message_timestamps=tuple(m.timestamp for m in final),
            parent_session_dir=tmp_path,
            system_prompt="system prompt",
        )
    )

    # A spec consumer sees exactly what fast-agent sent the model after compaction.
    last = trajectory.steps[-1]
    summary = current[1].first_text()
    assert _spec_context(trajectory, last.step_id) == [
        summary,
        "system prompt",
        "message 0",
        "message 22",
        "request 23",
    ]
    boundaries = [s for s in trajectory.steps if (s.extra or {}).get("context_management")]
    assert [s.message for s in boundaries] == ["Context compaction performed"] * 2
    by_id = {step.step_id: step for step in trajectory.steps}
    managements = [_context_management(boundary) for boundary in boundaries]
    for management in managements:
        copied = [by_id[i] for i in management["copied_step_ids"]]
        retained = management["retained_step_ids"]
        # Copies restate the retained steps, carry no usage, and never overlap removals.
        assert all(step.is_copied_context for step in copied)
        assert all(step.metrics is None and step.llm_call_count in (None, 0) for step in copied)
        assert [(s.extra or {})["copied_from_step_id"] for s in copied] == retained
        assert [by_id[i].message for i in retained] == [s.message for s in copied]
        assert not set(retained) & set(management["removed_step_ids"])
    # The second boundary removes the first boundary's summary with the compacted steps.
    assert boundaries[0].step_id in managements[1]["removed_step_ids"]
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["llm_usage_expected_call_count"] == 4


@pytest.mark.parametrize("retained_as", ["template", "tail"])
def test_copied_reasoning_stays_on_original_step(tmp_path: Path, retained_as: str):
    usage = {
        "schema": "fast-agent.usage/v2",
        "provider_attempts": [
            {
                "provider": "openai",
                "usage_schema": "openai-chat",
                "model": "test",
                "prompt": {"total": 12, "cache_read": 0},
                "completion": {"total": 3, "reasoning": 2},
                "tool_calls": 0,
            }
        ],
    }
    assistant = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="answer")],
        channels={
            REASONING: [TextContent(type="text", text="original reasoning")],
            FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage))],
        },
        timestamp=BASE,
        is_template=retained_as == "template",
    )
    if retained_as == "template":
        archived = [assistant, _message(1)]
        current = _checkpoint(tmp_path, archived, templates=1, tail=0)
    else:
        archived = [_message(1), assistant]
        current = _checkpoint(tmp_path, archived, tail=1)
    original_history = [message.model_copy(deep=True) for message in archived]

    trajectory = _trajectory(current, tmp_path)
    original, copied = [step for step in trajectory.steps if step.source == "agent"]
    assert original.reasoning_content == "original reasoning"
    assert original.metrics is not None
    assert original.llm_call_count == 1
    assert copied.is_copied_context
    assert copied.message == original.message
    assert (copied.extra or {})["copied_from_step_id"] == original.step_id
    assert copied.reasoning_content is None
    assert copied.metrics is None
    assert copied.llm_call_count == 0
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["llm_usage_expected_call_count"] == 1
    assert trajectory.final_metrics.extra["llm_usage_observed_call_count"] == 1
    assert trajectory.final_metrics.extra["observed_reasoning_tokens_lower_bound"] == 2
    assert archived == original_history


def test_summary_call_is_embedded_and_accounted(tmp_path: Path):
    archived = [_message(0), *_exchange(1), _message(2), *_exchange(3)]
    current = _with_summary_call(_checkpoint(tmp_path, archived, tail=3))
    trajectory = _trajectory([*current, _message(10)], tmp_path)

    boundary = next(s for s in trajectory.steps if (s.extra or {}).get("context_management"))
    management = _context_management(boundary)
    assert "summary_call" not in management
    assert boundary.observation is not None
    [reference] = boundary.observation.results[0].subagent_trajectory_ref or []
    [child] = trajectory.subagent_trajectories or []
    assert reference.trajectory_id == child.trajectory_id
    assert [step.message for step in child.steps] == ["summarize", "generated summary"]
    assert child.extra is not None
    assert child.extra["input_step_ids"] == management["removed_step_ids"]
    metrics = trajectory.final_metrics
    assert metrics is not None and metrics.extra is not None
    assert metrics.extra["subagent_prompt_tokens"] == 100
    assert metrics.extra["observed_prompt_tokens_lower_bound"] == 100
    assert metrics.extra["observed_completion_tokens_lower_bound"] == 20
    assert metrics.extra["observed_cached_tokens_lower_bound"] == 0
    assert metrics.extra["accounting"] == {
        "schema": "fast-agent.accounting/v1",
        "scope": "observed",
        "provider_usage_complete": metrics.extra["llm_usage_calls_complete"],
        "observed_token_availability": {
            "prompt_tokens": True,
            "completion_tokens": True,
            "cached_tokens": True,
        },
    }
    assert metrics.extra["summary_compaction_usage_complete"] is True
    assert "accounting_scope" not in metrics.extra


def _as_provider_checkpoint(messages: list[PromptMessageExtended]) -> list[PromptMessageExtended]:
    """Turn the summary checkpoint into an opaque provider-native one."""
    checkpoint = next(m for m in messages if FAST_AGENT_COMPACTION_CHANNEL in (m.channels or {}))
    assert checkpoint.channels is not None
    block = checkpoint.channels[FAST_AGENT_COMPACTION_CHANNEL][0]
    assert isinstance(block, TextContent)
    metadata = json.loads(block.text)
    metadata.update(strategy="openai_compaction", prompt=None)
    metadata["summary_request"] = "Responses request ending in a compaction_trigger input item"
    block.text = json.dumps(metadata)
    checkpoint.content = [TextContent(type="text", text="[COMPACTED HISTORY] opaque checkpoint")]
    checkpoint.channels = {
        **checkpoint.channels,
        "openai-compaction-items": [TextContent(type="text", text="{}")],
    }
    return messages


def test_provider_checkpoint_boundary_is_typed_and_accounted(tmp_path: Path):
    archived = [_message(0), *_exchange(1), _message(2), *_exchange(3)]
    current = _as_provider_checkpoint(_with_summary_call(_checkpoint(tmp_path, archived, tail=3)))
    trajectory = _trajectory([*current, _message(10)], tmp_path)

    boundary = next(s for s in trajectory.steps if (s.extra or {}).get("context_management"))
    management = _context_management(boundary)
    assert management["strategy"] == "openai_compaction"
    assert management["boundary"] == "replace"
    # The model-visible replacement is the checkpoint's description, not a summary.
    assert _spec_context(trajectory, trajectory.steps[-1].step_id)[0] == (
        "[COMPACTED HISTORY] opaque checkpoint"
    )
    [child] = trajectory.subagent_trajectories or []
    assert child.steps[0].message == ("Responses request ending in a compaction_trigger input item")
    metrics = trajectory.final_metrics
    assert metrics is not None and metrics.extra is not None
    assert metrics.extra["provider_checkpoint_compactions"] == 1
    assert metrics.extra["subagent_prompt_tokens"] == 100
    assert "provider-native strategy" in (trajectory.notes or "")


def test_summary_checkpoint_is_not_counted_as_provider_native(tmp_path: Path):
    archived = [_message(0), *_exchange(1), _message(2), *_exchange(3)]
    current = _with_summary_call(_checkpoint(tmp_path, archived, tail=3))
    trajectory = _trajectory([*current, _message(10)], tmp_path)

    boundary = next(s for s in trajectory.steps if (s.extra or {}).get("context_management"))
    assert _context_management(boundary)["strategy"] == "summary"
    assert trajectory.final_metrics is not None and trajectory.final_metrics.extra is not None
    assert "provider_checkpoint_compactions" not in trajectory.final_metrics.extra
    assert "provider-native strategy" not in (trajectory.notes or "")
