from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
)

from fast_agent.constants import (
    ANTHROPIC_SERVER_TOOLS_CHANNEL,
    FAST_AGENT_RETRY,
    FAST_AGENT_TIMING,
    FAST_AGENT_TOOL_METADATA,
    FAST_AGENT_TOOL_TIMING,
    FAST_AGENT_USAGE,
    OPENAI_ASSISTANT_MESSAGE_ITEMS,
)
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import save_json
from fast_agent.privacy.sanitizer import PrivacyFilterModelInfo, RedactionSpan, SanitizedText
from fast_agent.session import (
    SessionAgentSnapshot,
    SessionContinuationSnapshot,
    SessionGitSnapshot,
    SessionGitStateSnapshot,
    SessionRequestSettingsSnapshot,
    SessionSnapshot,
    SessionTraceExporter,
)
from fast_agent.session.atif_models import AtifTrajectory
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.trace_export_atif import (
    AtifRunSource,
    _package_version,
    build_atif_fanout_trajectory,
    build_atif_trajectory,
)
from fast_agent.session.trace_export_errors import (
    SessionExportAmbiguousAgentError,
    SessionExportPrivacyFilterError,
    SessionExportReadError,
    SessionExportWriteError,
)
from fast_agent.session.trace_export_models import DatasetUploadResult, ExportRequest
from fast_agent.types import COMMENTARY_PHASE, FINAL_ANSWER_PHASE, LlmStopReason

SESSION_ID = "2604201303-x5MNlH"
PARTIAL_ACCOUNTING = {
    "schema": "fast-agent.accounting/v1",
    "scope": "observed",
    "provider_usage_complete": False,
    "observed_token_availability": {
        "prompt_tokens": True,
        "completion_tokens": True,
        "cached_tokens": True,
    },
}
PDF_RESOURCE = EmbeddedResource(
    type="resource",
    resource=BlobResourceContents(
        uri="file:///tmp/report.pdf", mime_type="application/pdf", blob="cGRm"
    ),
)
AUDIO_LINK = ResourceLink(
    type="resource_link",
    uri="https://example.com/audio.mp3",
    mime_type="audio/mpeg",
    name="audio.mp3",
)
WAV_AUDIO = AudioContent(type="audio", data="d2F2", mime_type="audio/wav")
ATTACHED_PDF = "Attached file: report.pdf (application/pdf)"
ATTACHED_LINK = "Attached resource: audio.mp3 (audio/mpeg) — https://example.com/audio.mp3"
ATTACHED_WAV = "Attached audio (audio/wav)"


def _text(text: str) -> TextContent:
    return TextContent(type="text", text=text)


def _json_text(payload: object) -> list[TextContent]:
    return [_text(json.dumps(payload))]


def _usage(*attempts: dict[str, Any]) -> list[TextContent]:
    return _json_text({"schema": "fast-agent.usage/v2", "provider_attempts": list(attempts)})


def _attempt(prompt: dict[str, Any], completion: dict[str, Any], **fields: Any) -> dict[str, Any]:
    """An openai-chat provider attempt; ``fields`` override or extend the defaults."""
    return {
        "provider": "openai",
        "usage_schema": "openai-chat",
        "model": "model",
        "prompt": prompt,
        "completion": completion,
        "tool_calls": 0,
        **fields,
    }


def _codex_attempt(prompt: dict[str, Any], completion: dict[str, Any], **fields: Any) -> dict:
    return {
        "provider": "codexresponses",
        "usage_schema": "openai-responses",
        "model": "gpt-5.4",
        "prompt": prompt,
        "completion": completion,
        **fields,
        "raw_usage": {},
    }


def _user(*content: str | ContentBlock, **fields: Any) -> PromptMessageExtended:
    blocks = [_text(item) if isinstance(item, str) else item for item in content]
    return PromptMessageExtended(role="user", content=blocks, **fields)


def _assistant(*content: str | ContentBlock, **fields: Any) -> PromptMessageExtended:
    blocks = [_text(item) if isinstance(item, str) else item for item in content]
    return PromptMessageExtended(role="assistant", content=blocks, **fields)


def _call(name: str, arguments: dict[str, Any] | None = None) -> CallToolRequest:
    return CallToolRequest(
        method="tools/call", params=CallToolRequestParams(name=name, arguments=arguments)
    )


def _tool_use(
    text: str, call_id: str, name: str, arguments: dict[str, Any] | None = None, **fields: Any
) -> PromptMessageExtended:
    return _assistant(
        text,
        tool_calls={call_id: _call(name, arguments)},
        stop_reason=LlmStopReason.TOOL_USE,
        **fields,
    )


def _tool_result(
    call_id: str, *content: str | ContentBlock, is_error: bool = False
) -> PromptMessageExtended:
    blocks = [_text(item) if isinstance(item, str) else item for item in content]
    return _user(tool_results={call_id: CallToolResult(content=blocks, is_error=is_error)})


def _atif(
    *history: PromptMessageExtended,
    session_id: str = "session",
    agent_name: str = "agent",
    model_name: str = "model",
    provider: str = "openai",
) -> AtifTrajectory:
    return build_atif_trajectory(
        AtifRunSource(
            session_id=session_id,
            agent_name=agent_name,
            model_name=model_name,
            provider=provider,
            history=list(history),
            message_timestamps=(None,) * len(history),
        )
    )


def _write_session_snapshot(
    session_dir: Path,
    *,
    session_id: str,
    agents: dict[str, SessionAgentSnapshot],
    active_agent: str | None,
    cwd: str | None = None,
) -> None:
    snapshot = SessionSnapshot(
        session_id=session_id,
        created_at=datetime(2026, 4, 20, 13, 3, 0, tzinfo=timezone.utc),
        last_activity=datetime(2026, 4, 20, 13, 8, 0, tzinfo=timezone.utc),
        continuation=SessionContinuationSnapshot(
            active_agent=active_agent,
            cwd=cwd,
            agents=agents,
        ),
    )
    (session_dir / "session.json").write_text(
        json.dumps(snapshot.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )


def _write_history(path: Path, *, assistant_text: str) -> None:
    messages = [
        _user("hello"),
        _assistant(
            assistant_text,
            channels={"reasoning": [_text("thinking")]},
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(messages, str(path))


def _write_history_with_timestamps(
    path: Path,
    *,
    messages: list[PromptMessageExtended],
    timestamps: list[datetime | None],
) -> None:
    payload_messages: list[dict[str, object]] = []
    for message, timestamp in zip(messages, timestamps, strict=True):
        payload = message.model_dump(mode="json", exclude_none=True)
        if timestamp is not None:
            payload["timestamp"] = timestamp.astimezone(timezone.utc).isoformat()
        payload_messages.append(payload)
    path.write_text(
        json.dumps({"messages": payload_messages}, indent=2),
        encoding="utf-8",
    )


def _build_manager(tmp_path: Path) -> SessionManager:
    return SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        session_format=8,
    )


def _new_session(tmp_path: Path, session_id: str = SESSION_ID) -> tuple[SessionManager, Path]:
    manager = _build_manager(tmp_path)
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    return manager, session_dir


def _write_agent_session(
    session_dir: Path,
    messages: list[PromptMessageExtended] | None = None,
    *,
    agent: str = "dev",
    history_file: str = "history_dev.json",
    timestamps: list[datetime | None] | None = None,
    assistant_text: str = "done",
    cwd: str | None = None,
    **agent_fields: Any,
) -> None:
    """Write one agent history plus a session snapshot that makes it active."""
    history_path = session_dir / history_file
    if messages is None:
        _write_history(history_path, assistant_text=assistant_text)
    elif timestamps is not None:
        _write_history_with_timestamps(history_path, messages=messages, timestamps=timestamps)
    else:
        save_json(messages, str(history_path))
    _write_session_snapshot(
        session_dir,
        session_id=session_dir.name,
        active_agent=agent,
        cwd=cwd,
        agents={agent: SessionAgentSnapshot(history_file=history_file, **agent_fields)},
    )


def _session(
    tmp_path: Path,
    messages: list[PromptMessageExtended] | None = None,
    *,
    session_id: str = SESSION_ID,
    **kwargs: Any,
) -> tuple[SessionManager, Path]:
    manager, session_dir = _new_session(tmp_path, session_id)
    _write_agent_session(session_dir, messages, **kwargs)
    return manager, session_dir


def _export(
    manager: SessionManager,
    target: str | Path | None,
    output_path: Path | None,
    *,
    agent_name: str | None = "dev",
    privacy_sanitizer: Any = None,
    dataset_uploader: Any = None,
    progress_callback: Any = None,
    **request: Any,
):
    exporter = SessionTraceExporter(
        session_manager=manager,
        privacy_sanitizer=privacy_sanitizer,
        dataset_uploader=dataset_uploader,
        progress_callback=progress_callback,
    )
    return exporter.export(
        ExportRequest(target=target, agent_name=agent_name, output_path=output_path, **request)
    )


def _read_records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _codex_records(
    tmp_path: Path, messages: list[PromptMessageExtended] | None = None, **session: Any
) -> list[dict[str, Any]]:
    """Export a single-agent session as a codex trace and return its records."""
    manager, session_dir = _session(tmp_path, messages, **session)
    _export(manager, session_dir, tmp_path / "trace.jsonl")
    return _read_records(tmp_path / "trace.jsonl")


def _assistant_payloads(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        record["payload"]
        for record in records
        if record["type"] == "response_item"
        and record["payload"].get("type") == "message"
        and record["payload"].get("role") == "assistant"
    ]


class _FakePrivacySanitizer:
    @property
    def model_info(self) -> PrivacyFilterModelInfo:
        return PrivacyFilterModelInfo(backend="fake", repo_id="test/privacy")

    def sanitize_text(self, text: str) -> SanitizedText:
        spans: list[RedactionSpan] = []
        start = 0
        while True:
            index = text.find("Alice", start)
            if index < 0:
                break
            spans.append(RedactionSpan(label="private_person", start=index, end=index + 5))
            start = index + 5
        return SanitizedText(
            text=text.replace("Alice", "<PRIVATE_PERSON>"),
            spans=tuple(spans),
        )


def test_session_trace_exporter_writes_codex_trace(tmp_path: Path) -> None:
    manager, session_dir = _session(
        tmp_path,
        resolved_prompt="You are dev.",
        model="gpt-5.4",
        provider="codexresponses",
        request_settings=SessionRequestSettingsSnapshot(use_history=True),
    )

    progress: list[str] = []
    result = _export(
        manager,
        session_dir / "session.json",
        tmp_path / "trace.jsonl",
        agent_name=None,
        progress_callback=progress.append,
    )

    assert progress == [
        (
            "Export: preparing codex trace for agent 'dev' from 2 messages: "
            "1 user, 1 assistant, 0 tool calls, 0 tool results."
        )
    ]
    records = _read_records(tmp_path / "trace.jsonl")

    assert result.record_count == 9
    assert [record["type"] for record in records] == [
        "session_meta",
        "response_item",
        "event_msg",
        "event_msg",
        "turn_context",
        "response_item",
        "response_item",
        "response_item",
        "event_msg",
    ]
    assert records[0]["timestamp"] == "2026-04-20T13:03:00.000Z"
    assert all("timestamp" not in record for record in records[1:])
    assert records[0]["payload"]["id"] == SESSION_ID
    assert records[0]["payload"]["model_spec"] == "gpt-5.4"
    assert records[0]["payload"]["base_instructions"]["text"] == "You are dev."
    assert "harness" not in records[0]
    assert records[1]["payload"] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "You are dev."}],
    }
    assert records[2]["payload"]["type"] == "task_started"
    assert "started_at" not in records[2]["payload"]
    assert records[3]["payload"]["type"] == "user_message"
    assert records[3]["payload"]["message"] == "hello"
    turn_context = records[4]["payload"]
    assert turn_context["turn_id"] == "turn-1"
    assert turn_context["model_spec"] == "gpt-5.4"
    for absent in ("current_date", "developer_instructions", "approval_policy", "sandbox_policy"):
        assert absent not in turn_context
    assert records[5]["payload"]["type"] == "message"
    assert records[5]["payload"]["role"] == "user"
    assert records[5]["payload"]["content"] == [{"type": "input_text", "text": "hello"}]
    assert records[6]["payload"] == {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "thinking"}],
    }
    assert records[7]["payload"]["type"] == "message"
    assert records[7]["payload"]["role"] == "assistant"
    assert records[7]["payload"]["content"] == [{"type": "output_text", "text": "done"}]
    assert records[7]["payload"]["end_turn"] is True
    assert "phase" not in records[7]["payload"]
    assert records[8]["payload"]["type"] == "task_complete"
    assert records[8]["payload"]["last_agent_message"] == "done"


def test_session_trace_exporter_writes_atif_v18_with_tool_observation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session_id = "2604201303-atif"
    manager, session_dir = _new_session(tmp_path, session_id)
    call_id = "call_shell_1"
    error_call_id = "call_shell_2"
    messages = [
        _user(
            "check Alice's directory",
            ImageContent(type="image", data="aW1hZ2U=", mime_type="image/png"),
            AudioContent(type="audio", data="YXVkaW8=", mime_type="audio/mp3"),
            AudioContent(type="audio", data="YXVkaW8=", mime_type="audio/x-unknown"),
        ),
        _assistant(
            "I'll inspect it.",
            tool_calls={
                call_id: CallToolRequest(
                    params=CallToolRequestParams(name="shell", arguments={"command": "pwd"})
                ),
                error_call_id: CallToolRequest(
                    params=CallToolRequestParams(
                        name="shell", arguments={"command": "missing-command"}
                    )
                ),
            },
            channels={
                "reasoning": [_text("Use the shell tool.")],
                FAST_AGENT_USAGE: _usage(
                    _codex_attempt(
                        {"total": 15, "cache_read": 2, "cache_write": 0, "tool_use": 0},
                        {"total": 0, "reasoning": 0},
                        tool_calls=0,
                        cost_usd=0.0,
                    ),
                    _codex_attempt(
                        {"total": 20, "cache_read": 5, "cache_write": 0, "tool_use": 2},
                        {"total": 8, "reasoning": 3},
                        tool_calls=2,
                        cost_usd=0.01,
                    ),
                ),
                FAST_AGENT_TIMING: [_text('{"duration_ms": 1200, "ttft_ms": 150}')],
            },
        ),
        PromptMessageExtended(
            role="user",
            tool_results={
                error_call_id: CallToolResult(content=[_text("command not found")], is_error=True),
                call_id: CallToolResult(content=[_text("/workspace")], is_error=False),
            },
            channels={
                FAST_AGENT_TOOL_TIMING: _json_text(
                    {
                        call_id: {"timing_ms": 25, "transport_channel": "stdio"},
                        error_call_id: {"timing_ms": 10},
                    }
                ),
                FAST_AGENT_TOOL_METADATA: _json_text({call_id: {"server": "filesystem"}}),
            },
        ),
        _assistant(
            "The directory is /workspace.",
            channels={
                FAST_AGENT_USAGE: _usage(
                    _codex_attempt(
                        {"total": 0, "cache_read": 0, "cache_write": 0, "tool_use": 0},
                        {"total": 0, "reasoning": 0},
                        tool_calls=0,
                        cost_usd=0.0,
                    )
                )
            },
        ),
    ]
    trajectory_dir = session_dir / "trajectories"
    trajectory_dir.mkdir()
    child_messages = [_user("inspect cwd"), _assistant("child complete")]
    (trajectory_dir / "child.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "trajectory_id": "traj_child_1",
                "session_id": session_id,
                "parent_agent_name": "dev",
                "agent_name": "worker",
                "tool_name": "shell",
                "parent_tool_call_id": call_id,
                "use_history": False,
                "started_at": "2026-04-20T13:03:01Z",
                "completed_at": "2026-04-20T13:03:02Z",
                "usage_summary": {
                    "prompt": {"total": 11, "cache_read": 3, "tool_use": 1},
                    "completion": {"total": 4, "reasoning": 2},
                    "provider_attempts": 1,
                    "tool_calls": 0,
                },
                "messages": [message.model_dump(mode="json") for message in child_messages],
            }
        ),
        encoding="utf-8",
    )
    _write_agent_session(
        session_dir,
        messages,
        resolved_prompt="You are dev.",
        model_spec="codexresponses.gpt-5.4?reasoning=high",
        provider="codexresponses",
    )

    child_reads = 0
    read_text = Path.read_text

    def track_child_reads(path: Path, *args, **kwargs) -> str:
        nonlocal child_reads
        if path.parent == trajectory_dir:
            child_reads += 1
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", track_child_reads)
    result = _export(manager, session_dir, None, format="atif")

    payload = json.loads(result.output_path.read_text(encoding="utf-8"))
    assert result.output_path.name == f"{session_id}__dev__atif.json"
    assert payload["schema_version"] == "ATIF-v1.8"
    assert payload["session_id"] == session_id
    assert payload["agent"]["model_name"] == "codexresponses.gpt-5.4?reasoning=high"
    assert [step["source"] for step in payload["steps"]] == [
        "system",
        "user",
        "agent",
        "agent",
    ]
    assert payload["steps"][0]["message"] == "You are dev."
    assert payload["steps"][1]["message"][1:] == [
        {
            "type": "image",
            "source": {"media_type": "image/png", "path": "data:image/png;base64,aW1hZ2U="},
        },
        {
            "type": "audio",
            "source": {"media_type": "audio/mpeg", "path": "data:audio/mpeg;base64,YXVkaW8="},
        },
    ]
    tool_step = payload["steps"][2]
    assert tool_step["reasoning_effort"] == "high"
    assert tool_step["extra"] == {"duration_ms": 1200, "ttft_ms": 150}
    assert tool_step["tool_calls"][0] == {
        "tool_call_id": call_id,
        "function_name": "shell",
        "arguments": {"command": "pwd"},
    }
    assert tool_step["tool_calls"][1]["tool_call_id"] == error_call_id
    results_by_id = {
        result["source_call_id"]: result for result in tool_step["observation"]["results"]
    }
    assert results_by_id[error_call_id]["extra"]["is_error"] is True
    assert results_by_id[error_call_id]["extra"]["timing_ms"] == 10
    assert results_by_id[call_id]["extra"] == {
        "is_error": False,
        "timing_ms": 25,
        "transport_channel": "stdio",
        "tool_metadata": {"server": "filesystem"},
    }
    assert results_by_id[call_id]["subagent_trajectory_ref"] == [
        {
            "trajectory_id": "traj_child_1",
            "session_id": session_id,
            "extra": {"agent_name": "worker"},
        }
    ]
    assert payload["subagent_trajectories"][0]["trajectory_id"] == "traj_child_1"
    assert payload["subagent_trajectories"][0]["agent"]["name"] == "worker"
    child_extra = payload["subagent_trajectories"][0]["final_metrics"]["extra"]
    assert {key: child_extra[key] for key in _CHILD_EXTRA} == _CHILD_EXTRA
    assert child_reads == 1
    assert tool_step["metrics"]["cached_tokens"] == 7
    assert tool_step["metrics"]["extra"] == {
        "observed_prompt_tokens_lower_bound": 35,
        "observed_completion_tokens_lower_bound": 8,
        "observed_cached_tokens_lower_bound": 7,
        "observed_reasoning_tokens_lower_bound": 3,
        "observed_tool_use_prompt_tokens_lower_bound": 2,
        "observed_cost_usd_lower_bound": 0.01,
        "provider": "codexresponses",
        "usage_schema": "openai-responses",
        "model": "gpt-5.4",
        "reasoning_tokens": 3,
        "tool_use_prompt_tokens": 2,
        "tool_calls": 2,
        "cache_write_tokens": 0,
        "usage_provider_attempt_count": 2,
        "raw_usage": [{}, {}],
    }
    final_metrics = payload["final_metrics"]
    assert final_metrics["total_prompt_tokens"] == 46
    assert final_metrics["total_completion_tokens"] == 12
    assert final_metrics["total_cached_tokens"] == 10
    assert final_metrics["total_steps"] == 4
    final_extra = final_metrics["extra"]
    assert {key: final_extra[key] for key in _ROOT_EXTRA} == _ROOT_EXTRA

    private_output = tmp_path / "private-atif.json"
    private_output.write_text("stale", encoding="utf-8")
    private_result = _export(
        manager,
        session_dir,
        private_output,
        privacy_sanitizer=_FakePrivacySanitizer(),
        format="atif",
        privacy_filter=True,
    )
    private_payload = json.loads(private_output.read_text(encoding="utf-8"))
    assert private_payload["steps"][1]["message"][0]["text"] == (
        "check <PRIVATE_PERSON>'s directory"
    )
    assert private_result.redaction is not None
    assert private_result.redaction.total == 1


_CHILD_EXTRA = {
    "total_reasoning_tokens": 2,
    "total_tool_use_tokens": 1,
    "llm_usage_expected_call_count": 1,
    "llm_usage_observed_call_count": 1,
    "llm_usage_calls_complete": True,
    "observed_prompt_tokens_lower_bound": 11,
    "observed_completion_tokens_lower_bound": 4,
    "observed_cached_tokens_lower_bound": 3,
}
_ROOT_EXTRA = {
    "total_reasoning_tokens": 5,
    "total_tool_use_tokens": 3,
    "root_prompt_tokens": 35,
    "root_completion_tokens": 8,
    "root_cached_tokens": 7,
    "subagent_prompt_tokens": 11,
    "subagent_completion_tokens": 4,
    "subagent_cached_tokens": 3,
    "llm_usage_expected_call_count": 4,
    "llm_usage_observed_call_count": 4,
    "llm_usage_calls_complete": True,
    "observed_prompt_tokens_lower_bound": 46,
    "observed_completion_tokens_lower_bound": 12,
    "observed_cached_tokens_lower_bound": 10,
}


def test_atif_passthrough_final_does_not_meter_the_tool_call_twice() -> None:
    from fast_agent.agents.tool_runner import ToolRunner

    request = _tool_use(
        "calling",
        "c",
        "echo",
        channels={
            FAST_AGENT_TIMING: _json_text({"duration_ms": 50}),
            FAST_AGENT_USAGE: _usage(
                _attempt({"total": 10}, {"total": 2}, tool_calls=1, cost_usd=0.01)
            ),
        },
    )
    result = _tool_result("c", "raw output")
    runner = ToolRunner(agent=Mock(), messages=[])
    runner._last_message = request
    final = runner._synthesize_passthrough_assistant(result)
    history = [_user("hello"), request, result, final]
    source = AtifRunSource(
        session_id="test",
        agent_name="agent",
        model_name="model",
        provider="openai",
        history=history,
        message_timestamps=(None,) * len(history),
    )
    root = build_atif_fanout_trajectory(session_id="test", sources=[source]).to_json_dict()
    [child] = root["subagent_trajectories"]
    _, call, terminal = child["steps"]
    assert call["extra"]["duration_ms"] == 50
    assert call["llm_call_count"] == 1
    assert terminal["message"] == "raw output"
    assert terminal["llm_call_count"] == 0
    assert terminal["extra"]["synthetic_final"] is True
    assert "metrics" not in terminal and "duration_ms" not in terminal["extra"]
    for trajectory in (child, root):
        metrics = trajectory["final_metrics"]
        assert metrics["total_prompt_tokens"] == 10
        assert metrics["total_completion_tokens"] == 2
        assert metrics["total_cost_usd"] == pytest.approx(0.01)
        assert metrics["extra"]["llm_usage_expected_call_count"] == 1
        assert metrics["extra"]["llm_usage_observed_call_count"] == 1
        assert metrics["extra"]["observed_prompt_tokens_lower_bound"] == 10


def test_atif_orphan_result_is_retained_and_sanitized_in_persisted_export(tmp_path: Path) -> None:
    manager, session_dir = _session(tmp_path, [_tool_result("missing", "Alice", is_error=True)])
    result = _export(
        manager,
        session_dir,
        None,
        format="atif",
        privacy_filter=True,
        privacy_sanitizer=_FakePrivacySanitizer(),
    )
    payload = json.loads(result.output_path.read_text())
    [diagnostic] = payload["steps"]
    assert diagnostic["source"] == "system"
    assert "Incomplete history" in diagnostic["message"]
    [evidence] = diagnostic["observation"]["results"]
    assert "source_call_id" not in evidence
    assert evidence["content"] == "<PRIVATE_PERSON>"
    assert evidence["extra"]["unmatched_tool_call_id"] == "missing"
    assert evidence["extra"]["is_error"] is True
    assert payload["final_metrics"]["extra"]["llm_usage_expected_call_count"] == 0


def test_atif_keeps_sibling_content_and_matched_results_in_an_incomplete_batch() -> None:
    response = _user(
        "Please inspect the parent directory too",
        tool_results={
            "known": CallToolResult(content=[_text("ok")]),
            "unknown": CallToolResult(content=[_text("unattributed")]),
        },
    )
    steps = _atif(_tool_use("run", "known", "echo"), response).to_json_dict()["steps"]
    call, diagnostic, sibling = steps
    assert call["observation"]["results"][0]["content"] == "ok"
    [evidence] = diagnostic["observation"]["results"]
    assert evidence["content"] == "unattributed"
    assert sibling["source"] == "user"
    assert sibling["message"] == "Please inspect the parent directory too"


def test_atif_late_results_and_reused_call_ids_match_only_pending_calls() -> None:
    steps = _atif(
        _tool_use("first", "a", "echo"),
        _tool_use("unrelated", "b", "echo"),
        _tool_result("a", "late"),
        _tool_use("second", "a", "echo"),
        _tool_result("a", "new"),
    ).to_json_dict()["steps"]
    first, unrelated, second = steps
    assert first["observation"]["results"][0]["content"] == "late"
    assert "observation" not in unrelated
    assert second["observation"]["results"][0]["content"] == "new"


def test_atif_ambiguous_result_is_not_assigned_to_the_nearest_call() -> None:
    first, second, *diagnostics, third = _atif(
        _tool_use("first", "a", "echo"),
        _tool_use("second", "a", "echo"),
        _tool_result("a", "unknown origin"),
        _tool_result("a", "also unknown"),
        _tool_use("third", "a", "echo"),
        _tool_result("a", "known"),
    ).to_json_dict()["steps"]
    assert "observation" not in first and "observation" not in second
    evidence = [step["observation"]["results"][0] for step in diagnostics]
    assert [result["content"] for result in evidence] == ["unknown origin", "also unknown"]
    assert all(result["extra"]["reason"] == "ambiguous_call" for result in evidence)
    assert third["observation"]["results"][0]["content"] == "known"


def test_atif_preserves_interleaved_message_and_tool_result_content() -> None:
    first = ImageContent(type="image", data="b25l", mime_type="image/png")
    second = ImageContent(type="image", data="dHdv", mime_type="image/png")
    user, call, final = _atif(
        _user(first, "caption", WAV_AUDIO, "compare", second),
        _tool_use("use tool", "c", "inspect"),
        _tool_result("c", "start", first, "middle", WAV_AUDIO, "end"),
        _assistant("plain", "text"),
    ).to_json_dict()["steps"]

    def parts(content: list[dict[str, Any]]) -> list[tuple[str, str | bytes]]:
        return [
            (
                part["type"],
                part["text"]
                if "text" in part
                else base64.b64decode(part["source"]["path"].split(",", 1)[1], validate=True),
            )
            for part in content
        ]

    assert parts(user["message"]) == [
        ("image", b"one"),
        ("text", "caption"),
        ("audio", b"wav"),
        ("text", "compare"),
        ("image", b"two"),
    ]
    assert parts(call["observation"]["results"][0]["content"]) == [
        ("text", "start"),
        ("image", b"one"),
        ("text", "middle"),
        ("audio", b"wav"),
        ("text", "end"),
    ]
    assert final["message"] == "plain\ntext"


def test_atif_package_version_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def package_version(_distribution_name: str) -> str:
        nonlocal calls
        calls += 1
        return "0.9.9"

    monkeypatch.setattr(
        "fast_agent.session.trace_export_atif.version",
        package_version,
    )
    _package_version.cache_clear()
    try:
        assert _package_version() == "0.9.9"
        assert _package_version() == "0.9.9"
        assert calls == 1
    finally:
        _package_version.cache_clear()


def test_atif_omits_unknown_tool_use_tokens() -> None:
    def trajectory(tool_use_tokens: int | None) -> dict[str, Any]:
        attempt = {
            "provider": "anthropic",
            "usage_schema": "anthropic",
            "model": "claude-sonnet-5",
            "prompt": {
                "total": 112,
                "uncached": 112,
                "cache_read": 0,
                "cache_write": 0,
                "tool_use": tool_use_tokens,
            },
            "completion": {"total": 54},
            "tool_calls": 1,
            "raw_usage": {"input_tokens": 112, "output_tokens": 54},
        }
        message = _assistant("done", channels={FAST_AGENT_USAGE: _usage(attempt)})
        return _atif(
            message,
            session_id="2607150938-atif",
            agent_name="test",
            model_name="claude-sonnet-5",
            provider="anthropic",
        ).to_json_dict()

    unknown = trajectory(None)
    assert "tool_use_prompt_tokens" not in unknown["steps"][0]["metrics"]["extra"]
    assert "total_tool_use_tokens" not in unknown["final_metrics"]["extra"]

    reported_zero = trajectory(0)
    assert reported_zero["steps"][0]["metrics"]["extra"]["tool_use_prompt_tokens"] == 0
    assert reported_zero["final_metrics"]["extra"]["total_tool_use_tokens"] == 0


def test_atif_records_provider_retry_and_clean_boundary() -> None:
    retry = {
        "schema": "fast-agent.retry/v1",
        "provider_attempts": 2,
        "retries": [
            {
                "attempt": 1,
                "max_attempts": 3,
                "wait_seconds": 10.0,
                "error_type": "StreamIdleTimeoutError",
                "error_message": "No stream events were received for 120.0 seconds.",
                "reason": "stream_idle",
                "boundary": {
                    "kind": "completed_tool_call",
                    "message_index": 2,
                    "tool_call_ids": ["call_1"],
                },
                "stream_events_received": 7,
            }
        ],
    }
    message = _assistant("recovered", channels={FAST_AGENT_RETRY: _json_text(retry)})

    step = _atif(message).steps[0]
    assert step.llm_call_count == 2
    assert step.extra == {"retry": retry}


def _assert_extra(extra: dict[str, Any] | None, expected: dict[str, Any]) -> None:
    assert extra is not None
    assert {key: extra[key] for key in expected} == expected


def test_atif_final_metrics_require_complete_llm_step_usage() -> None:
    known = PromptMessageExtended(
        role="assistant",
        channels={
            FAST_AGENT_USAGE: _usage(
                _attempt({"total": 10, "cache_read": 0}, {"total": 2}, cost_usd=0.01)
            )
        },
    )
    trajectory = _atif(known, PromptMessageExtended(role="assistant"))

    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens is None
    assert trajectory.final_metrics.total_completion_tokens is None
    assert trajectory.final_metrics.total_cached_tokens is None
    assert trajectory.final_metrics.total_cost_usd is None
    assert trajectory.steps[0].metrics is not None
    assert trajectory.steps[0].metrics.prompt_tokens == 10
    assert trajectory.steps[0].metrics.completion_tokens == 2
    assert trajectory.steps[0].metrics.cached_tokens == 0
    assert trajectory.steps[0].metrics.cost_usd == pytest.approx(0.01)
    assert trajectory.steps[1].metrics is None
    _assert_extra(
        trajectory.final_metrics.extra,
        {
            "llm_usage_expected_call_count": 2,
            "llm_usage_observed_call_count": 1,
            "llm_usage_call_coverage_ratio": 0.5,
            "accounting": PARTIAL_ACCOUNTING,
            "llm_usage_calls_complete": False,
            "observed_prompt_tokens_lower_bound": 10,
            "observed_completion_tokens_lower_bound": 2,
            "observed_cached_tokens_lower_bound": 0,
            "observed_cost_usd_lower_bound": pytest.approx(0.01),
        },
    )

    payload = trajectory.to_json_dict()
    for absent in (
        "total_prompt_tokens",
        "total_completion_tokens",
        "total_cached_tokens",
        "total_cost_usd",
    ):
        assert absent not in payload["final_metrics"]
    restored = AtifTrajectory.model_validate(payload)
    assert restored.final_metrics is not None
    assert restored.final_metrics.total_prompt_tokens is None
    assert restored.final_metrics.extra == trajectory.final_metrics.extra


def test_atif_usage_coverage_counts_provider_attempts_within_one_step() -> None:
    message = PromptMessageExtended(
        role="assistant",
        channels={
            FAST_AGENT_USAGE: _usage(
                _attempt({"total": 10, "cache_read": 1}, {"total": 2}),
                _attempt({"total": 20, "cache_read": 2}, {"total": 3}),
            )
        },
    )

    trajectory = _atif(message)

    assert trajectory.steps[0].llm_call_count == 2
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens == 30
    assert trajectory.final_metrics.total_completion_tokens == 5
    assert trajectory.final_metrics.total_cached_tokens == 3
    _assert_extra(
        trajectory.final_metrics.extra,
        {
            "llm_usage_expected_call_count": 2,
            "llm_usage_observed_call_count": 2,
            "llm_usage_calls_complete": True,
        },
    )


def test_atif_retry_with_missing_attempt_keeps_known_usage_as_lower_bound() -> None:
    retry = {"schema": "fast-agent.retry/v1", "provider_attempts": 2, "retries": []}
    message = PromptMessageExtended(
        role="assistant",
        channels={
            FAST_AGENT_USAGE: _usage(_attempt({"total": 10, "cache_read": 1}, {"total": 2})),
            FAST_AGENT_RETRY: _json_text(retry),
        },
    )

    trajectory = _atif(message)

    assert trajectory.steps[0].llm_call_count == 2
    assert trajectory.steps[0].metrics is not None
    assert trajectory.steps[0].metrics.prompt_tokens == 10
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens is None
    assert trajectory.final_metrics.total_completion_tokens is None
    assert trajectory.final_metrics.total_cached_tokens is None
    _assert_extra(
        trajectory.final_metrics.extra,
        {
            "llm_usage_expected_call_count": 2,
            "llm_usage_observed_call_count": 1,
            "accounting": PARTIAL_ACCOUNTING,
            "llm_usage_calls_complete": False,
            "observed_prompt_tokens_lower_bound": 10,
            "observed_completion_tokens_lower_bound": 2,
            "observed_cached_tokens_lower_bound": 1,
        },
    )


def test_atif_fanout_totals_include_all_model_routes() -> None:
    def source(index: int) -> AtifRunSource:
        attempt = _attempt(
            {"total": 10 * index, "cache_read": index, "tool_use": index},
            {"total": 2 * index, "reasoning": index},
            model=f"model-{index}",
            cost_usd=index / 100,
        )
        return AtifRunSource(
            session_id="session",
            agent_name=f"agent-{index}",
            model_name=f"model-{index}",
            provider="openai",
            history=[
                _user("run"),
                _assistant(f"done {index}", channels={FAST_AGENT_USAGE: _usage(attempt)}),
            ],
            message_timestamps=(None, None),
        )

    trajectory = build_atif_fanout_trajectory(
        session_id="session",
        sources=[source(1), source(2)],
    )

    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens == 30
    assert trajectory.final_metrics.total_completion_tokens == 6
    assert trajectory.final_metrics.total_cached_tokens == 3
    assert trajectory.final_metrics.total_cost_usd == pytest.approx(0.03)
    assert trajectory.final_metrics.total_steps == len(trajectory.steps)
    _assert_extra(
        trajectory.final_metrics.extra,
        {
            "total_reasoning_tokens": 3,
            "total_tool_use_tokens": 3,
            "llm_usage_expected_call_count": 2,
            "llm_usage_observed_call_count": 2,
            "llm_usage_calls_complete": True,
            "observed_prompt_tokens_lower_bound": 30,
            "observed_completion_tokens_lower_bound": 6,
            "observed_cached_tokens_lower_bound": 3,
        },
    )


def test_atif_fanout_propagates_missing_usage_and_known_lower_bounds() -> None:
    known_usage = _usage(_attempt({"total": 10, "cache_read": 1}, {"total": 2}, model="known"))
    sources = [
        AtifRunSource(
            session_id="session",
            agent_name=name,
            model_name=name,
            provider="openai",
            history=[PromptMessageExtended(role="assistant", channels=channels)],
            message_timestamps=(None,),
        )
        for name, channels in (("known", {FAST_AGENT_USAGE: known_usage}), ("unknown", None))
    ]

    trajectory = build_atif_fanout_trajectory(
        session_id="session",
        sources=sources,
    )

    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens is None
    assert trajectory.final_metrics.total_completion_tokens is None
    assert trajectory.final_metrics.total_cached_tokens is None
    assert trajectory.final_metrics.total_cost_usd is None
    _assert_extra(
        trajectory.final_metrics.extra,
        {
            "llm_usage_expected_call_count": 2,
            "llm_usage_observed_call_count": 1,
            "accounting": PARTIAL_ACCOUNTING,
            "llm_usage_calls_complete": False,
            "observed_prompt_tokens_lower_bound": 10,
            "observed_completion_tokens_lower_bound": 2,
            "observed_cached_tokens_lower_bound": 1,
        },
    )


def test_session_trace_exporter_treats_latest_target_case_insensitively(tmp_path: Path) -> None:
    manager, _ = _session(
        tmp_path, request_settings=SessionRequestSettingsSnapshot(use_history=True)
    )

    result = _export(manager, "LATEST", tmp_path / "trace.jsonl", agent_name=None)

    assert result.session_id == SESSION_ID
    assert result.output_path == tmp_path / "trace.jsonl"


def test_session_trace_exporter_includes_git_metadata(tmp_path: Path) -> None:
    manager, session_dir = _new_session(tmp_path, "2604201303-gitMd")
    _write_history(session_dir / "history_dev.json", assistant_text="done")

    def git_snapshot(commit: str, minute: int, branch: str, **fields: Any) -> SessionGitSnapshot:
        return SessionGitSnapshot(
            cwd=str(tmp_path),
            repository_root=str(tmp_path),
            commit=commit,
            captured_at=datetime(2026, 4, 20, 13, minute, 1, tzinfo=timezone.utc),
            remote_url="https://github.com/fast-agent-ai/fast-agent.git",
            github_repository="fast-agent-ai/fast-agent",
            branch=branch,
            **fields,
        )

    snapshot = SessionSnapshot(
        session_id=session_dir.name,
        created_at=datetime(2026, 4, 20, 13, 3, 0, tzinfo=timezone.utc),
        last_activity=datetime(2026, 4, 20, 13, 8, 0, tzinfo=timezone.utc),
        continuation=SessionContinuationSnapshot(
            active_agent="dev",
            cwd=str(tmp_path),
            git=SessionGitStateSnapshot(
                started=git_snapshot("a" * 40, 3, "main"),
                current=git_snapshot("b" * 40, 8, "feature/git-aware", dirty=True),
            ),
            agents={
                "dev": SessionAgentSnapshot(
                    history_file="history_dev.json",
                    request_settings=SessionRequestSettingsSnapshot(use_history=True),
                )
            },
        ),
    )
    (session_dir / "session.json").write_text(
        json.dumps(snapshot.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )

    _export(manager, session_dir, tmp_path / "trace.jsonl", agent_name=None)

    git = _read_records(tmp_path / "trace.jsonl")[0]["payload"]["git"]
    assert git["started"]["commit"] == "a" * 40
    assert git["started"]["github_repository"] == "fast-agent-ai/fast-agent"
    assert git["current"]["commit"] == "b" * 40
    assert git["current"]["branch"] == "feature/git-aware"
    assert git["current"]["dirty"] is True


def test_session_trace_exporter_context_window_falls_back_to_model(
    tmp_path: Path,
) -> None:
    manager, session_dir = _session(
        tmp_path, model="gpt-5.4", model_spec="custom-overlay", provider="codexresponses"
    )

    _export(manager, session_dir / "session.json", tmp_path / "trace.jsonl", agent_name=None)
    records = _read_records(tmp_path / "trace.jsonl")

    assert records[0]["payload"]["model_spec"] == "custom-overlay"
    assert records[1]["payload"]["type"] == "task_started"
    assert records[1]["payload"]["model_context_window"] == 272000
    assert records[3]["payload"]["model"] == "gpt-5.4"
    assert records[3]["payload"]["model_spec"] == "custom-overlay"


def test_session_trace_exporter_preserves_assistant_commentary_phase(tmp_path: Path) -> None:
    records = _codex_records(
        tmp_path,
        [
            _user("hello"),
            _assistant(
                "Planning next action.",
                phase=COMMENTARY_PHASE,
                stop_reason=LlmStopReason.END_TURN,
            ),
        ],
        request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
    )

    assert _assistant_payloads(records) == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Planning next action."}],
            "end_turn": True,
            "phase": "commentary",
        }
    ]


def test_session_trace_exporter_preserves_raw_openai_assistant_message_items(
    tmp_path: Path,
) -> None:
    def raw_item(phase: str, text: str) -> TextContent:
        return _text(
            json.dumps(
                {
                    "type": "message",
                    "role": "assistant",
                    "phase": phase,
                    "content": [{"type": "output_text", "text": text}],
                }
            )
        )

    records = _codex_records(
        tmp_path,
        [
            _user("hello"),
            _assistant(
                "Final answer.",
                channels={
                    OPENAI_ASSISTANT_MESSAGE_ITEMS: [
                        raw_item("commentary", "Checking the repo."),
                        raw_item("final_answer", "Final answer."),
                    ]
                },
                stop_reason=LlmStopReason.END_TURN,
            ),
        ],
    )

    assert _assistant_payloads(records) == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Checking the repo."}],
            "phase": "commentary",
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Final answer."}],
            "phase": "final_answer",
        },
    ]


def test_session_trace_exporter_exports_server_web_search_as_codex_call(
    tmp_path: Path,
) -> None:
    server_tool_use = {
        "type": "server_tool_use",
        "id": "ws_1",
        "name": "web_search",
        "status": "completed",
        "input": {"query": "fast-agent trace viewer"},
    }
    records = _codex_records(
        tmp_path,
        [
            _user("look this up"),
            _assistant(
                "I found a result.",
                channels={ANTHROPIC_SERVER_TOOLS_CHANNEL: _json_text(server_tool_use)},
                stop_reason=LlmStopReason.END_TURN,
            ),
        ],
    )
    web_search_calls = [
        record["payload"]
        for record in records
        if record["type"] == "response_item" and record["payload"].get("type") == "web_search_call"
    ]

    assert web_search_calls == [
        {
            "type": "web_search_call",
            "id": "ws_1",
            "status": "completed",
            "action": {"type": "search", "query": "fast-agent trace viewer"},
        }
    ]


@pytest.mark.parametrize(
    ("agent", "output_path", "expected_name"),
    [
        pytest.param("dev", Path("trace.jsonl"), "trace.jsonl", id="relative-output-path"),
        pytest.param("...", None, f"{SESSION_ID}__agent__codex.jsonl", id="default-output-path"),
    ],
)
def test_session_trace_exporter_resolves_output_paths_against_workspace_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    agent: str,
    output_path: Path | None,
    expected_name: str,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager, session_dir = _session(
        workspace,
        agent=agent,
        request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
    )
    other_cwd = tmp_path / "other-cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    result = _export(manager, session_dir, output_path, agent_name=agent)

    assert result.output_path == workspace / expected_name
    assert result.output_path.is_file()
    assert not (other_cwd / expected_name).exists()


def test_json_history_load_reuses_decoded_payload_for_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    history_path = tmp_path / "history_dev.json"
    timestamp = datetime(2026, 4, 22, 9, 15, tzinfo=timezone.utc)
    _write_history_with_timestamps(history_path, messages=[_user("hello")], timestamps=[timestamp])

    def _unexpected_reload(_path: str) -> list[PromptMessageExtended]:
        raise AssertionError("JSON history should be decoded only once")

    monkeypatch.setattr("fast_agent.session.trace_exporter.load_messages", _unexpected_reload)
    loaded = SessionTraceExporter(session_manager=_build_manager(tmp_path))._load_history(
        history_path
    )

    assert [message.all_text() for message in loaded.messages] == ["hello"]
    assert loaded.timestamps == (timestamp,)


def test_session_trace_exporter_uses_message_timestamps_for_turn_date(tmp_path: Path) -> None:
    turn_started_at = datetime(2026, 4, 22, 9, 15, 0, tzinfo=timezone.utc)
    records = _codex_records(
        tmp_path,
        [_user("hello"), _assistant("done", stop_reason=LlmStopReason.END_TURN)],
        history_file="history_dev.JSON",
        timestamps=[turn_started_at, turn_started_at + timedelta(seconds=5)],
    )

    assert records[0]["payload"]["timestamp"] == "2026-04-20T13:03:00.000Z"
    assert records[1]["payload"]["type"] == "task_started"
    assert records[1]["payload"]["started_at"] == int(turn_started_at.timestamp())
    assert records[1]["timestamp"] == "2026-04-22T09:15:00.000Z"
    assert records[2]["payload"]["type"] == "user_message"
    assert records[2]["timestamp"] == "2026-04-22T09:15:00.000Z"
    assert records[3]["type"] == "turn_context"
    assert "timestamp" not in records[3]
    assert records[3]["payload"]["current_date"] == "2026-04-22"
    assert records[4]["payload"]["role"] == "user"
    assert records[4]["timestamp"] == "2026-04-22T09:15:00.000Z"
    assert records[5]["payload"]["role"] == "assistant"
    assert records[5]["timestamp"] == "2026-04-22T09:15:05.000Z"
    assert records[6]["payload"]["type"] == "task_complete"
    assert records[6]["payload"]["completed_at"] == int(
        (turn_started_at + timedelta(seconds=5)).timestamp()
    )
    assert records[6]["payload"]["duration_ms"] == 5000
    assert records[6]["timestamp"] == "2026-04-22T09:15:05.000Z"


def test_session_trace_exporter_adds_turn_timing_from_fast_agent_channels(
    tmp_path: Path,
) -> None:
    records = _codex_records(
        tmp_path,
        [
            _user("hello"),
            _assistant(
                "done",
                channels={FAST_AGENT_TIMING: [_text('{"duration_ms": 1234.56, "ttft_ms": 321.4}')]},
                stop_reason=LlmStopReason.END_TURN,
            ),
        ],
        timestamps=[None, None],
    )

    turn_complete = records[-1]["payload"]
    assert turn_complete["type"] == "task_complete"
    assert turn_complete["duration_ms"] == 1235
    assert turn_complete["time_to_first_token_ms"] == 321


def test_session_trace_exporter_writes_native_codex_tool_items(tmp_path: Path) -> None:
    tool_use = _tool_use(
        "Using tools",
        "call_1",
        "execute",
        {"command": "pwd"},
        channels={
            "fast-agent-timing": [_text('{"duration_ms": 12.5, "ttft_ms": 3.0}')],
            "openai-reasoning-encrypted": [
                _text('{"type":"reasoning","encrypted_content":"abc","id":"r1"}')
            ],
        },
    )
    records = _codex_records(
        tmp_path,
        [tool_use, _tool_result("call_1", "process exit code was 0")],
        request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
    )

    assert [record["type"] for record in records[1:7]] == [
        "event_msg",
        "turn_context",
        "response_item",
        "response_item",
        "response_item",
        "event_msg",
    ]
    assert records[1]["payload"]["type"] == "task_started"
    assert records[3]["payload"] == {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Using tools"}],
    }
    assert records[4]["payload"] == {
        "type": "function_call",
        "name": "execute",
        "arguments": '{"command":"pwd"}',
        "call_id": "call_1",
    }
    assert records[5]["payload"] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "process exit code was 0",
        "status": "success",
    }
    assert records[6]["payload"]["type"] == "task_complete"
    assert records[6]["payload"]["last_agent_message"] == "Using tools"


def test_session_trace_exporter_applies_privacy_sanitizer_to_codex_text(
    tmp_path: Path,
) -> None:
    tool_use = _tool_use(
        "Using tools for Alice",
        "call_Alice",
        "lookup_Alice",
        {"query": "Alice"},
        channels={"reasoning": [_text("Thinking about Alice")]},
    )
    manager, session_dir = _session(
        tmp_path,
        [_user("hello Alice"), tool_use, _tool_result("call_Alice", "Alice result")],
        cwd="/home/Alice/work",
        resolved_prompt="Help Alice safely.",
    )

    result = _export(
        manager,
        session_dir,
        None,
        privacy_sanitizer=_FakePrivacySanitizer(),
        privacy_filter=True,
    )

    assert result.output_path == tmp_path / f"{SESSION_ID}__dev__codex-privacy.jsonl"
    assert result.redaction is not None
    assert result.redaction.total == 9
    assert result.redaction.by_label == {"private_person": 9}

    records = _read_records(result.output_path)
    session_meta = records[0]["payload"]
    assert session_meta["cwd"] == "/home/Alice/work"
    assert session_meta["base_instructions"]["text"] == "Help <PRIVATE_PERSON> safely."
    assert session_meta["privacy_filter"]["applied"] is True
    assert session_meta["privacy_filter"]["backend"] == "fake"
    redactions = session_meta["privacy_filter"]["redactions"]
    assert redactions["total"] == 9
    assert redactions["by_label"] == {"private_person": 9}
    assert redactions["elapsed_seconds"] >= 0

    payloads = [record["payload"] for record in records]

    def first(key: str, value: str, items: list[dict[str, Any]] = payloads) -> dict[str, Any]:
        return next(payload for payload in items if payload.get(key) == value)

    assert first("role", "developer")["content"][0]["text"] == "Help <PRIVATE_PERSON> safely."
    assert first("type", "user_message")["message"] == "hello <PRIVATE_PERSON>"
    function_call = first("type", "function_call")
    assert function_call["name"] == "lookup_Alice"
    assert function_call["call_id"] == "call_Alice"
    assert function_call["arguments"] == '{"query":"<PRIVATE_PERSON>"}'
    assert first("type", "function_call_output")["output"] == "<PRIVATE_PERSON> result"
    turn_complete = first("type", "task_complete", list(reversed(payloads)))
    assert turn_complete["last_agent_message"] == "Using tools for <PRIVATE_PERSON>"


def test_session_trace_exporter_requires_privacy_sanitizer_for_privacy_filter(
    tmp_path: Path,
) -> None:
    manager, session_dir = _session(tmp_path)

    with pytest.raises(SessionExportPrivacyFilterError):
        _export(manager, session_dir, tmp_path / "trace.jsonl", privacy_filter=True)
    assert not (tmp_path / "trace.jsonl").exists()


@pytest.mark.parametrize("export_format", ["codex", "atif"])
def test_privacy_filter_failure_neither_replaces_nor_uploads_trace(
    tmp_path: Path, export_format: str
) -> None:
    manager, session_dir = _session(tmp_path)
    path = tmp_path / "trace.jsonl"
    path.write_bytes(b"previous export")
    uploader = Mock()
    sanitizer = Mock(spec=_FakePrivacySanitizer)
    sanitizer.sanitize_text.side_effect = SessionExportPrivacyFilterError("token alignment failed")

    with pytest.raises(SessionExportPrivacyFilterError, match="token alignment failed"):
        _export(
            manager,
            session_dir,
            path,
            format=export_format,
            hf_dataset="owner/dataset",
            dataset_uploader=uploader,
            privacy_filter=True,
            privacy_sanitizer=sanitizer,
        )

    assert path.read_bytes() == b"previous export"
    uploader.upload.assert_not_called()


def test_session_trace_exporter_reports_privacy_filter_progress(tmp_path: Path) -> None:
    manager, session_dir = _session(
        tmp_path, assistant_text="done for Alice", resolved_prompt="Help Alice safely."
    )
    progress: list[str] = []

    _export(
        manager,
        session_dir,
        tmp_path / "trace.jsonl",
        privacy_sanitizer=_FakePrivacySanitizer(),
        progress_callback=progress.append,
        privacy_filter=True,
    )

    assert any(message.startswith("Privacy filter: sanitizing ") for message in progress)
    assert any(message.startswith("Privacy filter: overall ") for message in progress)
    assert any("100%" in message for message in progress)
    assert all("value(s)" not in message for message in progress)
    assert all("char(s)" not in message for message in progress)


def test_session_trace_exporter_uploads_sanitized_trace_to_hf_dataset(
    tmp_path: Path,
) -> None:
    manager, session_dir = _session(tmp_path, assistant_text="done for Alice")

    class _Uploader:
        def __init__(self) -> None:
            self.uploaded_text: str | None = None

        def upload(
            self,
            *,
            trace_path: Path,
            hf_url: str | None = None,
            dataset_repo: str | None = None,
            dataset_path: str | None = None,
        ) -> DatasetUploadResult:
            del dataset_path
            del hf_url
            repo = dataset_repo or "owner/dataset"
            self.uploaded_text = trace_path.read_text(encoding="utf-8")
            return DatasetUploadResult(
                repo_id=repo,
                path_in_repo=trace_path.name,
                commit_url="https://huggingface.co/datasets/owner/traces/commit/main",
                file_url=f"https://huggingface.co/datasets/{repo}/blob/main/{trace_path.name}",
            )

    uploader = _Uploader()
    result = _export(
        manager,
        session_dir,
        tmp_path / "trace.jsonl",
        dataset_uploader=uploader,
        privacy_sanitizer=_FakePrivacySanitizer(),
        hf_dataset="owner/dataset",
        privacy_filter=True,
    )

    assert result.upload is not None
    assert result.redaction is not None
    assert uploader.uploaded_text is not None
    assert "done for <PRIVATE_PERSON>" in uploader.uploaded_text
    assert "done for Alice" not in uploader.uploaded_text


def test_session_trace_exporter_marks_tool_errors_in_codex_output(tmp_path: Path) -> None:
    records = _codex_records(
        tmp_path,
        [
            _tool_use("Using tools", "call_1", "execute", {"command": "false"}),
            _tool_result("call_1", "process exit code was 1", is_error=True),
        ],
    )

    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "process exit code was 1",
        "status": "error",
    }


def test_session_trace_exporter_preserves_explicit_assistant_phase(tmp_path: Path) -> None:
    records = _codex_records(
        tmp_path,
        [
            _user("hello"),
            _assistant("done", phase=FINAL_ANSWER_PHASE, stop_reason=LlmStopReason.END_TURN),
        ],
    )

    assert records[5]["payload"]["type"] == "message"
    assert records[5]["payload"]["role"] == "assistant"
    assert records[5]["payload"]["phase"] == FINAL_ANSWER_PHASE


def test_session_trace_exporter_serializes_zero_argument_tool_calls_as_empty_object(
    tmp_path: Path,
) -> None:
    records = _codex_records(tmp_path, [_tool_use("Using tools", "call_1", "tool_function")])

    assert records[4]["type"] == "response_item"
    assert records[4]["payload"] == {
        "type": "function_call",
        "name": "tool_function",
        "arguments": "{}",
        "call_id": "call_1",
    }


def test_session_trace_exporter_uses_usage_metadata_for_model_and_token_count(
    tmp_path: Path,
) -> None:
    usage = _usage(
        _codex_attempt(
            {"total": 20, "cache_read": 3}, {"total": 0, "reasoning": 0}, model="gpt-5.3-codex"
        ),
        _codex_attempt(
            {"total": 25, "cache_read": 4, "cache_write": 0},
            {"total": 5, "reasoning": 1},
            model="gpt-5.3-codex",
        ),
    )
    records = _codex_records(
        tmp_path,
        [
            _user("hello"),
            _assistant(
                "done", channels={FAST_AGENT_USAGE: usage}, stop_reason=LlmStopReason.END_TURN
            ),
        ],
        request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
    )

    assert records[0]["payload"]["model_provider"] == "codexresponses"
    assert records[0]["payload"]["model_spec"] == "gpt-5.3-codex?service_tier=flex"
    assert records[1]["type"] == "event_msg"
    assert records[1]["payload"]["type"] == "task_started"
    assert records[1]["payload"]["model_context_window"] == 272000
    assert records[3]["type"] == "turn_context"
    assert records[3]["payload"]["model"] == "gpt-5.3-codex"
    assert records[3]["payload"]["model_spec"] == "gpt-5.3-codex?service_tier=flex"
    assert records[6]["type"] == "event_msg"
    token_usage = {
        "input_tokens": 45,
        "cached_input_tokens": 7,
        "output_tokens": 5,
        "reasoning_output_tokens": 1,
        "total_tokens": 50,
    }
    assert records[6]["payload"] == {
        "type": "token_count",
        "info": {
            "total_token_usage": token_usage,
            "last_token_usage": token_usage,
            "model_context_window": 272000,
        },
    }


def test_session_trace_exporter_preserves_user_attachment_content(tmp_path: Path) -> None:
    python_file = EmbeddedResource(
        type="resource",
        resource=TextResourceContents(
            uri="file:///tmp/example.py", mime_type="text/x-python", text="print('hello')"
        ),
    )
    records = _codex_records(
        tmp_path,
        [
            _user("summarize these", python_file, PDF_RESOURCE, AUDIO_LINK, WAV_AUDIO),
            _assistant("done", stop_reason=LlmStopReason.END_TURN),
        ],
    )

    assert records[4]["type"] == "response_item"
    assert records[4]["payload"] == {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": text}
            for text in (
                "summarize these",
                (
                    '<fastagent:file title="example.py" mimetype="text/x-python">\n'
                    "print('hello')\n"
                    "</fastagent:file>"
                ),
                ATTACHED_PDF,
                ATTACHED_LINK,
                ATTACHED_WAV,
            )
        ],
    }


@pytest.mark.parametrize(
    ("result_content", "expected_output"),
    [
        pytest.param(
            ["Fetched resource", PDF_RESOURCE, AUDIO_LINK, WAV_AUDIO],
            [
                {"type": "input_text", "text": "Fetched resource"},
                {"type": "input_file", "file_data": "cGRm", "filename": "report.pdf"},
                {"type": "input_file", "file_url": "https://example.com/audio.mp3"},
                {"type": "input_file", "file_data": "d2F2"},
            ],
            id="non-text-outputs",
        ),
        pytest.param(
            [
                "Fetched report",
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri="file:///tmp/report-a.pdf", mime_type="application/pdf", blob="YQ=="
                    ),
                ),
                "Fetched audio",
                AUDIO_LINK,
            ],
            [
                {"type": "input_text", "text": "Fetched report"},
                {"type": "input_file", "file_data": "YQ==", "filename": "report-a.pdf"},
                {"type": "input_text", "text": "Fetched audio"},
                {"type": "input_file", "file_url": "https://example.com/audio.mp3"},
            ],
            id="item-order",
        ),
    ],
)
def test_session_trace_exporter_preserves_rich_tool_output_items(
    tmp_path: Path,
    result_content: list[str | ContentBlock],
    expected_output: list[dict[str, str]],
) -> None:
    records = _codex_records(
        tmp_path,
        [
            _tool_use("Using tools", "call_1", "download", {"target": "report"}),
            _tool_result("call_1", *result_content),
        ],
    )

    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": expected_output,
        "status": "success",
    }


def test_session_trace_exporter_preserves_user_content_alongside_tool_outputs(
    tmp_path: Path,
) -> None:
    tool_result = _user(
        "Please also inspect the parent directory",
        tool_results={
            "call_1": CallToolResult(content=[_text("process exit code was 0")], is_error=False)
        },
    )
    records = _codex_records(
        tmp_path,
        [_tool_use("Using tools", "call_1", "execute", {"command": "pwd"}), tool_result],
    )

    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "message",
        "role": "user",
        "content": [{"type": "input_text", "text": "Please also inspect the parent directory"}],
    }
    assert records[6]["type"] == "response_item"
    assert records[6]["payload"] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "process exit code was 0",
        "status": "success",
    }


def test_session_trace_exporter_preserves_assistant_attachment_content(tmp_path: Path) -> None:
    image = ImageContent(type="image", data="aW1hZ2U=", mime_type="image/png")
    records = _codex_records(
        tmp_path,
        [
            _user("show me the results"),
            _assistant(
                "Here they are",
                image,
                PDF_RESOURCE,
                AUDIO_LINK,
                WAV_AUDIO,
                stop_reason=LlmStopReason.END_TURN,
            ),
        ],
    )

    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "output_text", "text": "Here they are"},
            {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="},
            {"type": "output_text", "text": ATTACHED_PDF},
            {"type": "output_text", "text": ATTACHED_LINK},
            {"type": "output_text", "text": ATTACHED_WAV},
        ],
        "end_turn": True,
    }


def test_session_trace_exporter_requires_agent_when_multiple_histories_exist(
    tmp_path: Path,
) -> None:
    manager, session_dir = _new_session(tmp_path)
    _write_history(session_dir / "history_dev.json", assistant_text="dev")
    _write_history(session_dir / "history_other.json", assistant_text="other")
    _write_session_snapshot(
        session_dir,
        session_id=SESSION_ID,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(history_file="history_dev.json"),
            "other": SessionAgentSnapshot(history_file="history_other.json"),
        },
    )

    with pytest.raises(SessionExportAmbiguousAgentError):
        _export(manager, SESSION_ID, tmp_path / "trace.jsonl", agent_name=None)


def test_session_trace_exporter_wraps_invalid_snapshot_as_export_error(tmp_path: Path) -> None:
    manager, session_dir = _new_session(tmp_path)
    (session_dir / "session.json").write_text('{"schema_version": 2}', encoding="utf-8")

    with pytest.raises(SessionExportReadError, match="Failed to load session snapshot"):
        _export(manager, session_dir, tmp_path / "trace.jsonl", agent_name=None)


def test_session_trace_exporter_wraps_invalid_history_as_export_error(tmp_path: Path) -> None:
    manager, session_dir = _session(tmp_path)
    (session_dir / "history_dev.json").write_text("{", encoding="utf-8")

    with pytest.raises(SessionExportReadError, match="Failed to load session history"):
        _export(manager, session_dir, tmp_path / "trace.jsonl")


def test_session_trace_exporter_wraps_output_write_errors(tmp_path: Path) -> None:
    manager, session_dir = _session(tmp_path)
    output_dir = tmp_path / "trace-dir"
    output_dir.mkdir()

    with pytest.raises(SessionExportWriteError, match="Failed to write trace export"):
        _export(manager, session_dir, output_dir)


def test_session_trace_exporter_uploads_trace_to_hugging_face_dataset(tmp_path: Path) -> None:
    manager, session_dir = _session(tmp_path)

    class _Uploader:
        def __init__(self) -> None:
            self.calls: list[tuple[str, Path, str | None]] = []

        def upload(
            self,
            *,
            trace_path: Path,
            hf_url: str | None = None,
            dataset_repo: str | None = None,
            dataset_path: str | None = None,
        ) -> DatasetUploadResult:
            self.calls.append((hf_url or dataset_repo or "", trace_path, dataset_path))
            return DatasetUploadResult(
                repo_id=dataset_repo or "owner/dataset",
                path_in_repo=dataset_path or "exports/trace.jsonl",
                commit_url="https://huggingface.co/datasets/owner/traces/commit/main",
                file_url=hf_url
                or f"https://huggingface.co/datasets/{dataset_repo}/blob/main/{dataset_path or trace_path.name}",
            )

    uploader = _Uploader()
    result = _export(
        manager,
        session_dir,
        tmp_path / "trace.jsonl",
        dataset_uploader=uploader,
        hf_dataset="owner/dataset",
        hf_dataset_path="exports/trace.jsonl",
    )

    assert uploader.calls == [
        ("hf://datasets/owner/dataset/exports/trace.jsonl", tmp_path / "trace.jsonl", None)
    ]
    assert result.upload is not None
    assert result.upload.repo_id == "owner/dataset"
    assert result.upload.path_in_repo == "exports/trace.jsonl"


def test_session_atif_reconstructs_archives_not_previous_snapshot(tmp_path: Path) -> None:
    from tests.unit.fast_agent.history.test_atif_reconstruction import (
        _checkpoint,
        _exchange,
        _message,
    )

    session_dir = tmp_path / "session"
    session_dir.mkdir()
    current = _checkpoint(session_dir, [_message(0), *_exchange(1), _message(2)])
    save_json(current + _exchange(3), str(session_dir / "history_agent.json"))
    # Previous is an overlapping checkpoint, never an additional source.
    save_json(current, str(session_dir / "history_agent.previous.json"))
    _write_session_snapshot(
        session_dir,
        session_id="session",
        active_agent="agent",
        agents={"agent": SessionAgentSnapshot(history_file="history_agent.json")},
    )
    output = tmp_path / "atif.json"
    exporter = SessionTraceExporter(session_manager=_build_manager(tmp_path))
    exporter.export(
        ExportRequest(target=session_dir, agent_name="agent", format="atif", output_path=output)
    )
    payload = json.loads(output.read_text())
    assert [
        call["tool_call_id"]
        for step in _original_steps(payload)
        for call in step.get("tool_calls", [])
    ] == ["call-1", "call-3"]
    assert [
        result["content"]
        for step in _original_steps(payload)
        for result in step.get("observation", {}).get("results", [])
    ] == ["output 1\n", "output 3\n"]

    before = output.read_bytes()
    next(session_dir.glob("compacted_*.json")).unlink()
    with pytest.raises(SessionExportReadError, match="archive"):
        exporter.export(
            ExportRequest(target=session_dir, agent_name="agent", format="atif", output_path=output)
        )
    assert output.read_bytes() == before


def _original_steps(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Audit view: original interactions, without boundaries or copied context."""
    steps = payload["steps"]
    assert isinstance(steps, list)
    return [
        step for step in steps if step["source"] != "system" and not step.get("is_copied_context")
    ]


def test_atif_records_why_a_model_call_failed_as_codes() -> None:
    """A provider error ends the turn in an error reply; ATIF has no error field, so
    the status and error type go to the step's `extra.provider_error` (no message
    text). Without retry records (a 413 isn't retried) this is the only place a trace
    reader finds the status."""
    import httpx2
    from openai import APIStatusError

    from fast_agent.llm.provider.error_utils import build_stream_failure_response

    request = httpx2.Request("POST", "https://router.huggingface.co/v1/chat/completions")
    error = APIStatusError(
        "Error code: 413 - {'error': 'request entity too large'}",
        response=httpx2.Response(413, request=request),
        body=None,
    )
    message = build_stream_failure_response("hf", error, "deepseek-ai/DeepSeek-V4.1-Flash")

    trajectory = _atif(message, provider="hf")

    step = trajectory.steps[0]
    assert step.extra is not None
    assert step.extra["provider_error"] == {
        "schema": "fast-agent.provider-error/v1",
        "error_type": "APIStatusError",
        "status": 413,
    }
    assert "entity too large" not in json.dumps(step.extra["provider_error"])


def test_atif_sanitization_caches_repeated_texts_while_counting_all_occurrences(
    tmp_path: Path,
) -> None:
    calls = 0
    base = _FakePrivacySanitizer()

    class _CountingSanitizer:
        @property
        def model_info(self) -> PrivacyFilterModelInfo:
            return base.model_info

        def sanitize_text(self, text: str) -> SanitizedText:
            nonlocal calls
            calls += 1
            return base.sanitize_text(text)

    manager, session_dir = _session(
        tmp_path,
        [_user("hello Alice"), _assistant("hello Alice", stop_reason=LlmStopReason.END_TURN)],
    )

    result = _export(
        manager,
        session_dir,
        tmp_path / "atif-private.json",
        privacy_sanitizer=_CountingSanitizer(),
        format="atif",
        privacy_filter=True,
    )

    assert calls == 1
    assert result.redaction is not None
    assert result.redaction.total == 2
    assert result.redaction.by_label == {"private_person": 2}
    assert result.redaction.elapsed is None


@pytest.mark.parametrize("trailing_json", ["null", "[]"])
def test_trailing_non_object_usage_payload_preserves_atif_vs_codex_selection(
    tmp_path: Path,
    trailing_json: str,
) -> None:
    usage = _usage(
        _codex_attempt(
            {"total": 25, "cache_read": 4, "cache_write": 0},
            {"total": 5, "reasoning": 1},
            model="gpt-5.3-codex",
        )
    )
    messages = [
        _user("hello"),
        _assistant(
            "done",
            channels={FAST_AGENT_USAGE: [*usage, _text(trailing_json)]},
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]

    trajectory = _atif(
        *messages,
        session_id=SESSION_ID,
        agent_name="dev",
        model_name="gpt-5.3-codex",
        provider="codexresponses",
    )
    assert trajectory.steps[1].metrics is None
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens is None
    _assert_extra(
        trajectory.final_metrics.extra,
        {"llm_usage_observed_call_count": 0, "llm_usage_calls_complete": False},
    )

    token_events = [
        record["payload"]
        for record in _codex_records(tmp_path, messages)
        if record["type"] == "event_msg" and record["payload"].get("type") == "token_count"
    ]
    assert len(token_events) == 1
    assert token_events[0]["info"]["last_token_usage"]["input_tokens"] == 25
