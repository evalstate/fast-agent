from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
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
        created_at=datetime(2026, 4, 20, 13, 3, 0),
        last_activity=datetime(2026, 4, 20, 13, 8, 0),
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
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text=assistant_text)],
            channels={
                "reasoning": [TextContent(type="text", text="thinking")],
            },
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
    )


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
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                resolved_prompt="You are dev.",
                model="gpt-5.4",
                provider="codexresponses",
                request_settings=SessionRequestSettingsSnapshot(use_history=True),
            )
        },
    )

    progress: list[str] = []
    exporter = SessionTraceExporter(session_manager=manager, progress_callback=progress.append)
    result = exporter.export(
        ExportRequest(
            target=session_dir / "session.json",
            agent_name=None,
            output_path=tmp_path / "trace.jsonl",
        )
    )

    assert progress == [
        (
            "Export: preparing codex trace for agent 'dev' from 2 messages: "
            "1 user, 1 assistant, 0 tool calls, 0 tool results."
        )
    ]
    lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]

    assert result.record_count == 9
    assert records[0]["type"] == "session_meta"
    assert records[0]["timestamp"] == "2026-04-20T13:03:00.000Z"
    assert records[0]["payload"]["id"] == session_id
    assert records[0]["payload"]["model_spec"] == "gpt-5.4"
    assert records[0]["payload"]["base_instructions"]["text"] == "You are dev."
    assert "harness" not in records[0]
    assert records[1]["type"] == "response_item"
    assert "timestamp" not in records[1]
    assert records[1]["payload"] == {
        "type": "message",
        "role": "developer",
        "content": [{"type": "input_text", "text": "You are dev."}],
    }
    assert records[2]["type"] == "event_msg"
    assert "timestamp" not in records[2]
    assert records[2]["payload"]["type"] == "task_started"
    assert "started_at" not in records[2]["payload"]
    assert records[3]["type"] == "event_msg"
    assert "timestamp" not in records[3]
    assert records[3]["payload"]["type"] == "user_message"
    assert records[3]["payload"]["message"] == "hello"
    assert records[4]["type"] == "turn_context"
    assert "timestamp" not in records[4]
    assert records[4]["payload"]["turn_id"] == "turn-1"
    assert "current_date" not in records[4]["payload"]
    assert records[4]["payload"]["model_spec"] == "gpt-5.4"
    assert "developer_instructions" not in records[4]["payload"]
    assert "approval_policy" not in records[4]["payload"]
    assert "sandbox_policy" not in records[4]["payload"]
    assert records[5]["type"] == "response_item"
    assert "timestamp" not in records[5]
    assert records[5]["payload"]["type"] == "message"
    assert records[5]["payload"]["role"] == "user"
    assert records[5]["payload"]["content"] == [{"type": "input_text", "text": "hello"}]
    assert records[6]["type"] == "response_item"
    assert "timestamp" not in records[6]
    assert records[6]["payload"] == {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "thinking"}],
    }
    assert "content" not in records[6]["payload"]
    assert "encrypted_content" not in records[6]["payload"]
    assert records[7]["type"] == "response_item"
    assert "timestamp" not in records[7]
    assert records[7]["payload"]["type"] == "message"
    assert records[7]["payload"]["role"] == "assistant"
    assert records[7]["payload"]["content"] == [{"type": "output_text", "text": "done"}]
    assert records[7]["payload"]["end_turn"] is True
    assert "phase" not in records[7]["payload"]
    assert records[8]["type"] == "event_msg"
    assert "timestamp" not in records[8]
    assert records[8]["payload"]["type"] == "task_complete"
    assert records[8]["payload"]["last_agent_message"] == "done"


def test_session_trace_exporter_writes_atif_v18_with_tool_observation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-atif"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    call_id = "call_shell_1"
    error_call_id = "call_shell_2"
    messages = [
        PromptMessageExtended(
            role="user",
            content=[
                TextContent(type="text", text="check Alice's directory"),
                ImageContent(type="image", data="aW1hZ2U=", mime_type="image/png"),
                AudioContent(type="audio", data="YXVkaW8=", mime_type="audio/mp3"),
                AudioContent(type="audio", data="YXVkaW8=", mime_type="audio/x-unknown"),
            ],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="I'll inspect it.")],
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
                "reasoning": [TextContent(type="text", text="Use the shell tool.")],
                FAST_AGENT_USAGE: [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "schema": "fast-agent.usage/v2",
                                "provider_attempts": [
                                    {
                                        "provider": "codexresponses",
                                        "usage_schema": "openai-responses",
                                        "model": "gpt-5.4",
                                        "prompt": {
                                            "total": 15,
                                            "cache_read": 2,
                                            "cache_write": 0,
                                            "tool_use": 0,
                                        },
                                        "completion": {"total": 0, "reasoning": 0},
                                        "tool_calls": 0,
                                        "cost_usd": 0.0,
                                        "raw_usage": {},
                                    },
                                    {
                                        "provider": "codexresponses",
                                        "usage_schema": "openai-responses",
                                        "model": "gpt-5.4",
                                        "prompt": {
                                            "total": 20,
                                            "cache_read": 5,
                                            "cache_write": 0,
                                            "tool_use": 2,
                                        },
                                        "completion": {
                                            "total": 8,
                                            "reasoning": 3,
                                        },
                                        "tool_calls": 2,
                                        "cost_usd": 0.01,
                                        "raw_usage": {},
                                    },
                                ],
                            }
                        ),
                    )
                ],
                FAST_AGENT_TIMING: [
                    TextContent(
                        type="text",
                        text='{"duration_ms": 1200, "ttft_ms": 150}',
                    )
                ],
            },
        ),
        PromptMessageExtended(
            role="user",
            tool_results={
                error_call_id: CallToolResult(
                    content=[TextContent(type="text", text="command not found")], is_error=True
                ),
                call_id: CallToolResult(
                    content=[TextContent(type="text", text="/workspace")], is_error=False
                ),
            },
            channels={
                FAST_AGENT_TOOL_TIMING: [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                call_id: {
                                    "timing_ms": 25,
                                    "transport_channel": "stdio",
                                },
                                error_call_id: {"timing_ms": 10},
                            }
                        ),
                    )
                ],
                FAST_AGENT_TOOL_METADATA: [
                    TextContent(
                        type="text",
                        text=json.dumps({call_id: {"server": "filesystem"}}),
                    )
                ],
            },
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="The directory is /workspace.")],
            channels={
                FAST_AGENT_USAGE: [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "schema": "fast-agent.usage/v2",
                                "provider_attempts": [
                                    {
                                        "provider": "codexresponses",
                                        "usage_schema": "openai-responses",
                                        "model": "gpt-5.4",
                                        "prompt": {
                                            "total": 0,
                                            "cache_read": 0,
                                            "cache_write": 0,
                                            "tool_use": 0,
                                        },
                                        "completion": {
                                            "total": 0,
                                            "reasoning": 0,
                                        },
                                        "tool_calls": 0,
                                        "cost_usd": 0.0,
                                        "raw_usage": {},
                                    }
                                ],
                            }
                        ),
                    )
                ]
            },
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    trajectory_dir = session_dir / "trajectories"
    trajectory_dir.mkdir()
    child_messages = [
        PromptMessageExtended(role="user", content=[TextContent(type="text", text="inspect cwd")]),
        PromptMessageExtended(
            role="assistant", content=[TextContent(type="text", text="child complete")]
        ),
    ]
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
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                resolved_prompt="You are dev.",
                model_spec="codexresponses.gpt-5.4?reasoning=high",
                provider="codexresponses",
            )
        },
    )

    child_reads = 0
    read_text = Path.read_text

    def track_child_reads(path: Path, *args, **kwargs) -> str:
        nonlocal child_reads
        if path.parent == trajectory_dir:
            child_reads += 1
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", track_child_reads)
    result = SessionTraceExporter(session_manager=manager).export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=None,
            format="atif",
        )
    )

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
    assert child_extra["total_reasoning_tokens"] == 2
    assert child_extra["total_tool_use_tokens"] == 1
    assert child_extra["llm_usage_expected_call_count"] == 1
    assert child_extra["llm_usage_observed_call_count"] == 1
    assert child_extra["llm_usage_calls_complete"] is True
    assert child_extra["observed_prompt_tokens_lower_bound"] == 11
    assert child_extra["observed_completion_tokens_lower_bound"] == 4
    assert child_extra["observed_cached_tokens_lower_bound"] == 3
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
    assert final_extra["total_reasoning_tokens"] == 5
    assert final_extra["total_tool_use_tokens"] == 3
    assert final_extra["root_prompt_tokens"] == 35
    assert final_extra["root_completion_tokens"] == 8
    assert final_extra["root_cached_tokens"] == 7
    assert final_extra["subagent_prompt_tokens"] == 11
    assert final_extra["subagent_completion_tokens"] == 4
    assert final_extra["subagent_cached_tokens"] == 3
    assert final_extra["llm_usage_expected_call_count"] == 4
    assert final_extra["llm_usage_observed_call_count"] == 4
    assert final_extra["llm_usage_calls_complete"] is True
    assert final_extra["observed_prompt_tokens_lower_bound"] == 46
    assert final_extra["observed_completion_tokens_lower_bound"] == 12
    assert final_extra["observed_cached_tokens_lower_bound"] == 10

    private_output = tmp_path / "private-atif.json"
    private_output.write_text("stale", encoding="utf-8")
    private_result = SessionTraceExporter(
        session_manager=manager,
        privacy_sanitizer=_FakePrivacySanitizer(),
    ).export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=private_output,
            format="atif",
            privacy_filter=True,
        )
    )
    private_payload = json.loads(private_output.read_text(encoding="utf-8"))
    assert private_payload["steps"][1]["message"][0]["text"] == (
        "check <PRIVATE_PERSON>'s directory"
    )
    assert private_result.redaction is not None
    assert private_result.redaction.total == 1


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
        usage = {
            "schema": "fast-agent.usage/v2",
            "provider_attempts": [
                {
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
                    "raw_usage": {
                        "input_tokens": 112,
                        "output_tokens": 54,
                    },
                },
            ],
        }
        message = PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="done")],
            channels={
                FAST_AGENT_USAGE: [
                    TextContent(type="text", text=json.dumps(usage)),
                ]
            },
        )

        return build_atif_trajectory(
            AtifRunSource(
                session_id="2607150938-atif",
                agent_name="test",
                model_name="claude-sonnet-5",
                provider="anthropic",
                history=[message],
                message_timestamps=(None,),
            )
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
    message = PromptMessageExtended(
        role="assistant",
        content=[TextContent(type="text", text="recovered")],
        channels={FAST_AGENT_RETRY: [TextContent(type="text", text=json.dumps(retry))]},
    )

    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id="session",
            agent_name="agent",
            model_name="model",
            provider="openai",
            history=[message],
            message_timestamps=(None,),
        )
    )

    step = trajectory.steps[0]
    assert step.llm_call_count == 2
    assert step.extra == {"retry": retry}


def test_atif_final_metrics_require_complete_llm_step_usage() -> None:
    usage = {
        "schema": "fast-agent.usage/v2",
        "provider_attempts": [
            {
                "provider": "openai",
                "usage_schema": "openai-chat",
                "model": "model",
                "prompt": {"total": 10, "cache_read": 0},
                "completion": {"total": 2},
                "tool_calls": 0,
                "cost_usd": 0.01,
            }
        ],
    }
    known = PromptMessageExtended(
        role="assistant",
        channels={FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage))]},
    )
    unknown = PromptMessageExtended(role="assistant")

    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id="session",
            agent_name="agent",
            model_name="model",
            provider="openai",
            history=[known, unknown],
            message_timestamps=(None, None),
        )
    )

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
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["llm_usage_expected_call_count"] == 2
    assert trajectory.final_metrics.extra["llm_usage_observed_call_count"] == 1
    assert trajectory.final_metrics.extra["llm_usage_call_coverage_ratio"] == 0.5
    assert trajectory.final_metrics.extra["accounting"] == {
        "schema": "fast-agent.accounting/v1",
        "scope": "observed",
        "provider_usage_complete": False,
        "observed_token_availability": {
            "prompt_tokens": True,
            "completion_tokens": True,
            "cached_tokens": True,
        },
    }
    assert trajectory.final_metrics.extra["llm_usage_calls_complete"] is False
    assert trajectory.final_metrics.extra["observed_prompt_tokens_lower_bound"] == 10
    assert trajectory.final_metrics.extra["observed_completion_tokens_lower_bound"] == 2
    assert trajectory.final_metrics.extra["observed_cached_tokens_lower_bound"] == 0
    assert trajectory.final_metrics.extra["observed_cost_usd_lower_bound"] == pytest.approx(0.01)

    payload = trajectory.to_json_dict()
    assert "total_prompt_tokens" not in payload["final_metrics"]
    assert "total_completion_tokens" not in payload["final_metrics"]
    assert "total_cached_tokens" not in payload["final_metrics"]
    assert "total_cost_usd" not in payload["final_metrics"]
    restored = AtifTrajectory.model_validate(payload)
    assert restored.final_metrics is not None
    assert restored.final_metrics.total_prompt_tokens is None
    assert restored.final_metrics.extra == trajectory.final_metrics.extra


def test_atif_usage_coverage_counts_provider_attempts_within_one_step() -> None:
    usage = {
        "schema": "fast-agent.usage/v2",
        "provider_attempts": [
            {
                "provider": "openai",
                "usage_schema": "openai-chat",
                "model": "model",
                "prompt": {"total": 10, "cache_read": 1},
                "completion": {"total": 2},
                "tool_calls": 0,
            },
            {
                "provider": "openai",
                "usage_schema": "openai-chat",
                "model": "model",
                "prompt": {"total": 20, "cache_read": 2},
                "completion": {"total": 3},
                "tool_calls": 0,
            },
        ],
    }
    message = PromptMessageExtended(
        role="assistant",
        channels={FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage))]},
    )

    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id="session",
            agent_name="agent",
            model_name="model",
            provider="openai",
            history=[message],
            message_timestamps=(None,),
        )
    )

    assert trajectory.steps[0].llm_call_count == 2
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens == 30
    assert trajectory.final_metrics.total_completion_tokens == 5
    assert trajectory.final_metrics.total_cached_tokens == 3
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["llm_usage_expected_call_count"] == 2
    assert trajectory.final_metrics.extra["llm_usage_observed_call_count"] == 2
    assert trajectory.final_metrics.extra["llm_usage_calls_complete"] is True


def test_atif_retry_with_missing_attempt_keeps_known_usage_as_lower_bound() -> None:
    usage = {
        "schema": "fast-agent.usage/v2",
        "provider_attempts": [
            {
                "provider": "openai",
                "usage_schema": "openai-chat",
                "model": "model",
                "prompt": {"total": 10, "cache_read": 1},
                "completion": {"total": 2},
                "tool_calls": 0,
            }
        ],
    }
    retry = {
        "schema": "fast-agent.retry/v1",
        "provider_attempts": 2,
        "retries": [],
    }
    message = PromptMessageExtended(
        role="assistant",
        channels={
            FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage))],
            FAST_AGENT_RETRY: [TextContent(type="text", text=json.dumps(retry))],
        },
    )

    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id="session",
            agent_name="agent",
            model_name="model",
            provider="openai",
            history=[message],
            message_timestamps=(None,),
        )
    )

    assert trajectory.steps[0].llm_call_count == 2
    assert trajectory.steps[0].metrics is not None
    assert trajectory.steps[0].metrics.prompt_tokens == 10
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens is None
    assert trajectory.final_metrics.total_completion_tokens is None
    assert trajectory.final_metrics.total_cached_tokens is None
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["llm_usage_expected_call_count"] == 2
    assert trajectory.final_metrics.extra["llm_usage_observed_call_count"] == 1
    assert trajectory.final_metrics.extra["accounting"] == {
        "schema": "fast-agent.accounting/v1",
        "scope": "observed",
        "provider_usage_complete": False,
        "observed_token_availability": {
            "prompt_tokens": True,
            "completion_tokens": True,
            "cached_tokens": True,
        },
    }
    assert trajectory.final_metrics.extra["llm_usage_calls_complete"] is False
    assert trajectory.final_metrics.extra["observed_prompt_tokens_lower_bound"] == 10
    assert trajectory.final_metrics.extra["observed_completion_tokens_lower_bound"] == 2
    assert trajectory.final_metrics.extra["observed_cached_tokens_lower_bound"] == 1


def test_atif_fanout_totals_include_all_model_routes() -> None:
    def source(index: int) -> AtifRunSource:
        usage = {
            "schema": "fast-agent.usage/v2",
            "provider_attempts": [
                {
                    "provider": "openai",
                    "usage_schema": "openai-chat",
                    "model": f"model-{index}",
                    "prompt": {
                        "total": 10 * index,
                        "cache_read": index,
                        "tool_use": index,
                    },
                    "completion": {"total": 2 * index, "reasoning": index},
                    "tool_calls": 0,
                    "cost_usd": index / 100,
                }
            ],
        }
        messages = [
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="run")],
            ),
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text=f"done {index}")],
                channels={FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage))]},
            ),
        ]
        return AtifRunSource(
            session_id="session",
            agent_name=f"agent-{index}",
            model_name=f"model-{index}",
            provider="openai",
            history=messages,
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
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["total_reasoning_tokens"] == 3
    assert trajectory.final_metrics.extra["total_tool_use_tokens"] == 3
    assert trajectory.final_metrics.extra["llm_usage_expected_call_count"] == 2
    assert trajectory.final_metrics.extra["llm_usage_observed_call_count"] == 2
    assert trajectory.final_metrics.extra["llm_usage_calls_complete"] is True
    assert trajectory.final_metrics.extra["observed_prompt_tokens_lower_bound"] == 30
    assert trajectory.final_metrics.extra["observed_completion_tokens_lower_bound"] == 6
    assert trajectory.final_metrics.extra["observed_cached_tokens_lower_bound"] == 3


def test_atif_fanout_propagates_missing_usage_and_known_lower_bounds() -> None:
    usage = {
        "schema": "fast-agent.usage/v2",
        "provider_attempts": [
            {
                "provider": "openai",
                "usage_schema": "openai-chat",
                "model": "known",
                "prompt": {"total": 10, "cache_read": 1},
                "completion": {"total": 2},
                "tool_calls": 0,
            }
        ],
    }
    sources = [
        AtifRunSource(
            session_id="session",
            agent_name="known",
            model_name="known",
            provider="openai",
            history=[
                PromptMessageExtended(
                    role="assistant",
                    channels={FAST_AGENT_USAGE: [TextContent(type="text", text=json.dumps(usage))]},
                )
            ],
            message_timestamps=(None,),
        ),
        AtifRunSource(
            session_id="session",
            agent_name="unknown",
            model_name="unknown",
            provider="openai",
            history=[PromptMessageExtended(role="assistant")],
            message_timestamps=(None,),
        ),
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
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["llm_usage_expected_call_count"] == 2
    assert trajectory.final_metrics.extra["llm_usage_observed_call_count"] == 1
    assert trajectory.final_metrics.extra["accounting"] == {
        "schema": "fast-agent.accounting/v1",
        "scope": "observed",
        "provider_usage_complete": False,
        "observed_token_availability": {
            "prompt_tokens": True,
            "completion_tokens": True,
            "cached_tokens": True,
        },
    }
    assert trajectory.final_metrics.extra["llm_usage_calls_complete"] is False
    assert trajectory.final_metrics.extra["observed_prompt_tokens_lower_bound"] == 10
    assert trajectory.final_metrics.extra["observed_completion_tokens_lower_bound"] == 2
    assert trajectory.final_metrics.extra["observed_cached_tokens_lower_bound"] == 1


def test_session_trace_exporter_treats_latest_target_case_insensitively(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                request_settings=SessionRequestSettingsSnapshot(use_history=True),
            )
        },
    )

    exporter = SessionTraceExporter(session_manager=manager)
    result = exporter.export(
        ExportRequest(
            target="LATEST",
            agent_name=None,
            output_path=tmp_path / "trace.jsonl",
        )
    )

    assert result.session_id == session_id
    assert result.output_path == tmp_path / "trace.jsonl"


def test_session_trace_exporter_includes_git_metadata(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-gitMd"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    snapshot = SessionSnapshot(
        session_id=session_id,
        created_at=datetime(2026, 4, 20, 13, 3, 0),
        last_activity=datetime(2026, 4, 20, 13, 8, 0),
        continuation=SessionContinuationSnapshot(
            active_agent="dev",
            cwd=str(tmp_path),
            git=SessionGitStateSnapshot(
                started=SessionGitSnapshot(
                    cwd=str(tmp_path),
                    repository_root=str(tmp_path),
                    commit="a" * 40,
                    captured_at=datetime(2026, 4, 20, 13, 3, 1, tzinfo=timezone.utc),
                    remote_url="https://github.com/fast-agent-ai/fast-agent.git",
                    github_repository="fast-agent-ai/fast-agent",
                    branch="main",
                ),
                current=SessionGitSnapshot(
                    cwd=str(tmp_path),
                    repository_root=str(tmp_path),
                    commit="b" * 40,
                    captured_at=datetime(2026, 4, 20, 13, 8, 1, tzinfo=timezone.utc),
                    remote_url="https://github.com/fast-agent-ai/fast-agent.git",
                    github_repository="fast-agent-ai/fast-agent",
                    branch="feature/git-aware",
                    dirty=True,
                ),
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

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name=None,
            output_path=tmp_path / "trace.jsonl",
        )
    )

    first_record = json.loads(
        (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    git = first_record["payload"]["git"]
    assert git["started"]["commit"] == "a" * 40
    assert git["started"]["github_repository"] == "fast-agent-ai/fast-agent"
    assert git["current"]["commit"] == "b" * 40
    assert git["current"]["branch"] == "feature/git-aware"
    assert git["current"]["dirty"] is True


def test_session_trace_exporter_context_window_falls_back_to_model(
    tmp_path: Path,
) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-overlay"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                model="gpt-5.4",
                model_spec="custom-overlay",
                provider="codexresponses",
            )
        },
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir / "session.json",
            agent_name=None,
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[0]["payload"]["model_spec"] == "custom-overlay"
    assert records[1]["payload"]["type"] == "task_started"
    assert records[1]["payload"]["model_context_window"] == 272000
    assert records[3]["payload"]["model"] == "gpt-5.4"
    assert records[3]["payload"]["model_spec"] == "custom-overlay"


def test_session_trace_exporter_preserves_assistant_commentary_phase(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Planning next action.")],
            phase=COMMENTARY_PHASE,
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
            )
        },
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    commentary_messages = [
        record["payload"]
        for record in records
        if record["type"] == "response_item"
        and record["payload"].get("type") == "message"
        and record["payload"].get("role") == "assistant"
    ]

    assert commentary_messages == [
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
    manager = _build_manager(tmp_path)
    session_id = "2604201303-raw-items"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Final answer.")],
            channels={
                OPENAI_ASSISTANT_MESSAGE_ITEMS: [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "type": "message",
                                "role": "assistant",
                                "phase": "commentary",
                                "content": [{"type": "output_text", "text": "Checking the repo."}],
                            }
                        ),
                    ),
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "type": "message",
                                "role": "assistant",
                                "phase": "final_answer",
                                "content": [{"type": "output_text", "text": "Final answer."}],
                            }
                        ),
                    ),
                ]
            },
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assistant_messages = [
        record["payload"]
        for record in records
        if record["type"] == "response_item"
        and record["payload"].get("type") == "message"
        and record["payload"].get("role") == "assistant"
    ]

    assert assistant_messages == [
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
    manager = _build_manager(tmp_path)
    session_id = "2604201303-web-search"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="look this up")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="I found a result.")],
            channels={
                ANTHROPIC_SERVER_TOOLS_CHANNEL: [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "type": "server_tool_use",
                                "id": "ws_1",
                                "name": "web_search",
                                "status": "completed",
                                "input": {"query": "fast-agent trace viewer"},
                            }
                        ),
                    )
                ]
            },
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]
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


def test_session_trace_exporter_uses_workspace_dir_for_relative_output_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = _build_manager(workspace)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
            )
        },
    )
    other_cwd = tmp_path / "other-cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    exporter = SessionTraceExporter(session_manager=manager)
    result = exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=Path("trace.jsonl"),
        )
    )

    assert result.output_path == workspace / "trace.jsonl"
    assert result.output_path.is_file()
    assert not (other_cwd / "trace.jsonl").exists()


def test_session_trace_exporter_uses_workspace_dir_for_default_output_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    manager = _build_manager(workspace)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="...",
        agents={
            "...": SessionAgentSnapshot(
                history_file="history_dev.json",
                request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
            )
        },
    )
    other_cwd = tmp_path / "other-cwd"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    exporter = SessionTraceExporter(session_manager=manager)
    result = exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="...",
            output_path=None,
        )
    )

    expected_path = workspace / f"{session_id}__agent__codex.jsonl"
    assert result.output_path == expected_path
    assert result.output_path.is_file()
    assert not (other_cwd / expected_path.name).exists()


def test_json_history_load_reuses_decoded_payload_for_timestamps(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    history_path = tmp_path / "history_dev.json"
    timestamp = datetime(2026, 4, 22, 9, 15, tzinfo=timezone.utc)
    _write_history_with_timestamps(
        history_path,
        messages=[
            PromptMessageExtended(
                role="user",
                content=[TextContent(type="text", text="hello")],
            )
        ],
        timestamps=[timestamp],
    )

    def _unexpected_reload(_path: str) -> list[PromptMessageExtended]:
        raise AssertionError("JSON history should be decoded only once")

    monkeypatch.setattr("fast_agent.session.trace_exporter.load_messages", _unexpected_reload)
    loaded = SessionTraceExporter(session_manager=_build_manager(tmp_path))._load_history(
        history_path
    )

    assert [message.all_text() for message in loaded.messages] == ["hello"]
    assert loaded.timestamps == (timestamp,)


def test_session_trace_exporter_uses_message_timestamps_for_turn_date(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    turn_started_at = datetime(2026, 4, 22, 9, 15, 0, tzinfo=timezone.utc)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="done")],
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    _write_history_with_timestamps(
        session_dir / "history_dev.JSON",
        messages=messages,
        timestamps=[turn_started_at, turn_started_at + timedelta(seconds=5)],
    )
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.JSON")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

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
    manager = _build_manager(tmp_path)
    session_id = "2604201303-timing"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="done")],
            channels={
                FAST_AGENT_TIMING: [
                    TextContent(
                        type="text",
                        text='{"duration_ms": 1234.56, "ttft_ms": 321.4}',
                    )
                ]
            },
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    _write_history_with_timestamps(
        session_dir / "history_dev.json",
        messages=messages,
        timestamps=[None, None],
    )
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    turn_complete = records[-1]["payload"]
    assert turn_complete["type"] == "task_complete"
    assert turn_complete["duration_ms"] == 1235
    assert turn_complete["time_to_first_token_ms"] == 321


def test_session_trace_exporter_writes_native_codex_tool_items(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Using tools")],
            tool_calls={
                "call_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="execute",
                        arguments={"command": "pwd"},
                    ),
                )
            },
            channels={
                "fast-agent-timing": [
                    TextContent(
                        type="text",
                        text='{"duration_ms": 12.5, "ttft_ms": 3.0}',
                    )
                ],
                "openai-reasoning-encrypted": [
                    TextContent(
                        type="text",
                        text='{"type":"reasoning","encrypted_content":"abc","id":"r1"}',
                    )
                ],
            },
            stop_reason=LlmStopReason.TOOL_USE,
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "call_1": CallToolResult(
                    content=[TextContent(type="text", text="process exit code was 0")],
                    is_error=False,
                )
            },
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
            )
        },
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[1]["type"] == "event_msg"
    assert records[1]["payload"]["type"] == "task_started"
    assert records[2]["type"] == "turn_context"
    assert records[3]["type"] == "response_item"
    assert records[3]["payload"] == {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "Using tools"}],
    }
    assert records[4]["type"] == "response_item"
    assert records[4]["payload"] == {
        "type": "function_call",
        "name": "execute",
        "arguments": '{"command":"pwd"}',
        "call_id": "call_1",
    }
    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "process exit code was 0",
        "status": "success",
    }
    assert records[6]["type"] == "event_msg"
    assert records[6]["payload"]["type"] == "task_complete"
    assert records[6]["payload"]["last_agent_message"] == "Using tools"


def test_session_trace_exporter_applies_privacy_sanitizer_to_codex_text(
    tmp_path: Path,
) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello Alice")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Using tools for Alice")],
            tool_calls={
                "call_Alice": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="lookup_Alice",
                        arguments={"query": "Alice"},
                    ),
                )
            },
            channels={
                "reasoning": [TextContent(type="text", text="Thinking about Alice")],
            },
            stop_reason=LlmStopReason.TOOL_USE,
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "call_Alice": CallToolResult(
                    content=[TextContent(type="text", text="Alice result")],
                    is_error=False,
                )
            },
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        cwd="/home/Alice/work",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                resolved_prompt="Help Alice safely.",
            )
        },
    )

    exporter = SessionTraceExporter(
        session_manager=manager,
        privacy_sanitizer=_FakePrivacySanitizer(),
    )
    result = exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=None,
            privacy_filter=True,
        )
    )

    assert result.output_path == tmp_path / f"{session_id}__dev__codex-privacy.jsonl"
    assert result.redaction is not None
    assert result.redaction.total == 9
    assert result.redaction.by_label == {"private_person": 9}

    records = [
        json.loads(line) for line in result.output_path.read_text(encoding="utf-8").splitlines()
    ]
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
    developer = next(payload for payload in payloads if payload.get("role") == "developer")
    assert developer["content"][0]["text"] == "Help <PRIVATE_PERSON> safely."
    user_event = next(payload for payload in payloads if payload.get("type") == "user_message")
    assert user_event["message"] == "hello <PRIVATE_PERSON>"
    function_call = next(payload for payload in payloads if payload.get("type") == "function_call")
    assert function_call["name"] == "lookup_Alice"
    assert function_call["call_id"] == "call_Alice"
    assert function_call["arguments"] == '{"query":"<PRIVATE_PERSON>"}'
    tool_output = next(
        payload for payload in payloads if payload.get("type") == "function_call_output"
    )
    assert tool_output["output"] == "<PRIVATE_PERSON> result"
    turn_complete = next(
        payload for payload in reversed(payloads) if payload.get("type") == "task_complete"
    )
    assert turn_complete["last_agent_message"] == "Using tools for <PRIVATE_PERSON>"


def test_session_trace_exporter_requires_privacy_sanitizer_for_privacy_filter(
    tmp_path: Path,
) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    with pytest.raises(SessionExportPrivacyFilterError):
        exporter.export(
            ExportRequest(
                target=session_dir,
                agent_name="dev",
                output_path=tmp_path / "trace.jsonl",
                privacy_filter=True,
            )
        )
    assert not (tmp_path / "trace.jsonl").exists()


def test_session_trace_exporter_reports_privacy_filter_progress(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done for Alice")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                resolved_prompt="Help Alice safely.",
            )
        },
    )
    progress: list[str] = []
    exporter = SessionTraceExporter(
        session_manager=manager,
        privacy_sanitizer=_FakePrivacySanitizer(),
        progress_callback=progress.append,
    )

    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
            privacy_filter=True,
        )
    )

    assert any(message.startswith("Privacy filter: sanitizing ") for message in progress)
    assert any(message.startswith("Privacy filter: overall ") for message in progress)
    assert any("100%" in message for message in progress)
    assert all("value(s)" not in message for message in progress)
    assert all("char(s)" not in message for message in progress)


def test_session_trace_exporter_uploads_sanitized_trace_to_hf_dataset(
    tmp_path: Path,
) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done for Alice")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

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
    exporter = SessionTraceExporter(
        session_manager=manager,
        dataset_uploader=uploader,
        privacy_sanitizer=_FakePrivacySanitizer(),
    )

    result = exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
            hf_dataset="owner/dataset",
            privacy_filter=True,
        )
    )

    assert result.upload is not None
    assert result.redaction is not None
    assert uploader.uploaded_text is not None
    assert "done for <PRIVATE_PERSON>" in uploader.uploaded_text
    assert "done for Alice" not in uploader.uploaded_text


def test_session_trace_exporter_marks_tool_errors_in_codex_output(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Using tools")],
            tool_calls={
                "call_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="execute",
                        arguments={"command": "false"},
                    ),
                )
            },
            stop_reason=LlmStopReason.TOOL_USE,
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "call_1": CallToolResult(
                    content=[TextContent(type="text", text="process exit code was 1")],
                    is_error=True,
                )
            },
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "process exit code was 1",
        "status": "error",
    }


def test_session_trace_exporter_preserves_explicit_assistant_phase(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="done")],
            phase=FINAL_ANSWER_PHASE,
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[5]["payload"]["type"] == "message"
    assert records[5]["payload"]["role"] == "assistant"
    assert records[5]["payload"]["phase"] == FINAL_ANSWER_PHASE


def test_session_trace_exporter_serializes_zero_argument_tool_calls_as_empty_object(
    tmp_path: Path,
) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Using tools")],
            tool_calls={
                "call_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(name="tool_function"),
                )
            },
            stop_reason=LlmStopReason.TOOL_USE,
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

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
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="done")],
            channels={
                FAST_AGENT_USAGE: [
                    TextContent(
                        type="text",
                        text=json.dumps(
                            {
                                "schema": "fast-agent.usage/v2",
                                "provider_attempts": [
                                    {
                                        "provider": "codexresponses",
                                        "usage_schema": "openai-responses",
                                        "model": "gpt-5.3-codex",
                                        "prompt": {"total": 20, "cache_read": 3},
                                        "completion": {"total": 0, "reasoning": 0},
                                        "raw_usage": {},
                                    },
                                    {
                                        "provider": "codexresponses",
                                        "usage_schema": "openai-responses",
                                        "model": "gpt-5.3-codex",
                                        "prompt": {
                                            "total": 25,
                                            "cache_read": 4,
                                            "cache_write": 0,
                                        },
                                        "completion": {"total": 5, "reasoning": 1},
                                        "raw_usage": {},
                                    },
                                ],
                            }
                        ),
                    )
                ]
            },
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(
                history_file="history_dev.json",
                request_settings=SessionRequestSettingsSnapshot(service_tier="flex"),
            )
        },
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[0]["payload"]["model_provider"] == "codexresponses"
    assert records[0]["payload"]["model_spec"] == "gpt-5.3-codex?service_tier=flex"
    assert records[1]["type"] == "event_msg"
    assert records[1]["payload"]["type"] == "task_started"
    assert records[1]["payload"]["model_context_window"] == 272000
    assert records[3]["type"] == "turn_context"
    assert records[3]["payload"]["model"] == "gpt-5.3-codex"
    assert records[3]["payload"]["model_spec"] == "gpt-5.3-codex?service_tier=flex"
    assert records[6]["type"] == "event_msg"
    assert records[6]["payload"] == {
        "type": "token_count",
        "info": {
            "total_token_usage": {
                "input_tokens": 45,
                "cached_input_tokens": 7,
                "output_tokens": 5,
                "reasoning_output_tokens": 1,
                "total_tokens": 50,
            },
            "last_token_usage": {
                "input_tokens": 45,
                "cached_input_tokens": 7,
                "output_tokens": 5,
                "reasoning_output_tokens": 1,
                "total_tokens": 50,
            },
            "model_context_window": 272000,
        },
    }


def test_session_trace_exporter_preserves_user_attachment_content(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[
                TextContent(type="text", text="summarize these"),
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(
                        uri="file:///tmp/example.py",
                        mime_type="text/x-python",
                        text="print('hello')",
                    ),
                ),
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri="file:///tmp/report.pdf",
                        mime_type="application/pdf",
                        blob="cGRm",
                    ),
                ),
                ResourceLink(
                    type="resource_link",
                    uri="https://example.com/audio.mp3",
                    mime_type="audio/mpeg",
                    name="audio.mp3",
                ),
                AudioContent(type="audio", data="d2F2", mime_type="audio/wav"),
            ],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="done")],
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[4]["type"] == "response_item"
    assert records[4]["payload"] == {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": "summarize these"},
            {
                "type": "input_text",
                "text": (
                    '<fastagent:file title="example.py" mimetype="text/x-python">\n'
                    "print('hello')\n"
                    "</fastagent:file>"
                ),
            },
            {
                "type": "input_text",
                "text": "Attached file: report.pdf (application/pdf)",
            },
            {
                "type": "input_text",
                "text": "Attached resource: audio.mp3 (audio/mpeg) — https://example.com/audio.mp3",
            },
            {
                "type": "input_text",
                "text": "Attached audio (audio/wav)",
            },
        ],
    }


def test_session_trace_exporter_preserves_non_text_tool_outputs(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Using tools")],
            tool_calls={
                "call_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="download",
                        arguments={"target": "report"},
                    ),
                )
            },
            stop_reason=LlmStopReason.TOOL_USE,
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "call_1": CallToolResult(
                    content=[
                        TextContent(type="text", text="Fetched resource"),
                        EmbeddedResource(
                            type="resource",
                            resource=BlobResourceContents(
                                uri="file:///tmp/report.pdf",
                                mime_type="application/pdf",
                                blob="cGRm",
                            ),
                        ),
                        ResourceLink(
                            type="resource_link",
                            uri="https://example.com/audio.mp3",
                            mime_type="audio/mpeg",
                            name="audio.mp3",
                        ),
                        AudioContent(type="audio", data="d2F2", mime_type="audio/wav"),
                    ],
                    is_error=False,
                )
            },
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": [
            {"type": "input_text", "text": "Fetched resource"},
            {
                "type": "input_file",
                "file_data": "cGRm",
                "filename": "report.pdf",
            },
            {
                "type": "input_file",
                "file_url": "https://example.com/audio.mp3",
            },
            {
                "type": "input_file",
                "file_data": "d2F2",
            },
        ],
        "status": "success",
    }


def test_session_trace_exporter_preserves_tool_output_item_order(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Using tools")],
            tool_calls={
                "call_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="download",
                        arguments={"target": "report"},
                    ),
                )
            },
            stop_reason=LlmStopReason.TOOL_USE,
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "call_1": CallToolResult(
                    content=[
                        TextContent(type="text", text="Fetched report"),
                        EmbeddedResource(
                            type="resource",
                            resource=BlobResourceContents(
                                uri="file:///tmp/report-a.pdf",
                                mime_type="application/pdf",
                                blob="YQ==",
                            ),
                        ),
                        TextContent(type="text", text="Fetched audio"),
                        ResourceLink(
                            type="resource_link",
                            uri="https://example.com/audio.mp3",
                            mime_type="audio/mpeg",
                            name="audio.mp3",
                        ),
                    ],
                    is_error=False,
                )
            },
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": [
            {"type": "input_text", "text": "Fetched report"},
            {
                "type": "input_file",
                "file_data": "YQ==",
                "filename": "report-a.pdf",
            },
            {"type": "input_text", "text": "Fetched audio"},
            {
                "type": "input_file",
                "file_url": "https://example.com/audio.mp3",
            },
        ],
        "status": "success",
    }


def test_session_trace_exporter_preserves_user_content_alongside_tool_outputs(
    tmp_path: Path,
) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Using tools")],
            tool_calls={
                "call_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="execute",
                        arguments={"command": "pwd"},
                    ),
                )
            },
            stop_reason=LlmStopReason.TOOL_USE,
        ),
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="Please also inspect the parent directory")],
            tool_results={
                "call_1": CallToolResult(
                    content=[TextContent(type="text", text="process exit code was 0")],
                    is_error=False,
                )
            },
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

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
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="show me the results")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[
                TextContent(type="text", text="Here they are"),
                ImageContent(type="image", data="aW1hZ2U=", mime_type="image/png"),
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri="file:///tmp/report.pdf",
                        mime_type="application/pdf",
                        blob="cGRm",
                    ),
                ),
                ResourceLink(
                    type="resource_link",
                    uri="https://example.com/audio.mp3",
                    mime_type="audio/mpeg",
                    name="audio.mp3",
                ),
                AudioContent(type="audio", data="d2F2", mime_type="audio/wav"),
            ],
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)
    exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
        )
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert records[5]["type"] == "response_item"
    assert records[5]["payload"] == {
        "type": "message",
        "role": "assistant",
        "content": [
            {"type": "output_text", "text": "Here they are"},
            {"type": "input_image", "image_url": "data:image/png;base64,aW1hZ2U="},
            {
                "type": "output_text",
                "text": "Attached file: report.pdf (application/pdf)",
            },
            {
                "type": "output_text",
                "text": "Attached resource: audio.mp3 (audio/mpeg) — https://example.com/audio.mp3",
            },
            {
                "type": "output_text",
                "text": "Attached audio (audio/wav)",
            },
        ],
        "end_turn": True,
    }


def test_session_trace_exporter_requires_agent_when_multiple_histories_exist(
    tmp_path: Path,
) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="dev")
    _write_history(session_dir / "history_other.json", assistant_text="other")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={
            "dev": SessionAgentSnapshot(history_file="history_dev.json"),
            "other": SessionAgentSnapshot(history_file="history_other.json"),
        },
    )

    exporter = SessionTraceExporter(session_manager=manager)

    with pytest.raises(SessionExportAmbiguousAgentError):
        exporter.export(
            ExportRequest(
                target=session_id,
                agent_name=None,
                output_path=tmp_path / "trace.jsonl",
            )
        )


def test_session_trace_exporter_wraps_invalid_snapshot_as_export_error(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    (session_dir / "session.json").write_text('{"schema_version": 2}', encoding="utf-8")

    exporter = SessionTraceExporter(session_manager=manager)

    with pytest.raises(SessionExportReadError, match="Failed to load session snapshot"):
        exporter.export(
            ExportRequest(
                target=session_dir,
                agent_name=None,
                output_path=tmp_path / "trace.jsonl",
            )
        )


def test_session_trace_exporter_wraps_invalid_history_as_export_error(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    (session_dir / "history_dev.json").write_text("{", encoding="utf-8")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    exporter = SessionTraceExporter(session_manager=manager)

    with pytest.raises(SessionExportReadError, match="Failed to load session history"):
        exporter.export(
            ExportRequest(
                target=session_dir,
                agent_name="dev",
                output_path=tmp_path / "trace.jsonl",
            )
        )


def test_session_trace_exporter_wraps_output_write_errors(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )
    output_dir = tmp_path / "trace-dir"
    output_dir.mkdir()

    exporter = SessionTraceExporter(session_manager=manager)

    with pytest.raises(SessionExportWriteError, match="Failed to write trace export"):
        exporter.export(
            ExportRequest(
                target=session_dir,
                agent_name="dev",
                output_path=output_dir,
            )
        )


def test_session_trace_exporter_uploads_trace_to_hugging_face_dataset(tmp_path: Path) -> None:
    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    _write_history(session_dir / "history_dev.json", assistant_text="done")
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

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
    exporter = SessionTraceExporter(
        session_manager=manager,
        dataset_uploader=uploader,
    )

    result = exporter.export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "trace.jsonl",
            hf_dataset="owner/dataset",
            hf_dataset_path="exports/trace.jsonl",
        )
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

    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id="session",
            agent_name="agent",
            model_name="model",
            provider="hf",
            history=[message],
            message_timestamps=(None,),
        )
    )

    step = trajectory.steps[0]
    assert step.extra is not None
    assert step.extra["provider_error"] == {
        "schema": "fast-agent.provider-error/v1",
        "error_type": "APIStatusError",
        "status": 413,
    }
    assert "entity too large" not in json.dumps(step.extra["provider_error"])


def test_trace_export_modules_resolve_runtime_type_hints() -> None:
    import inspect
    from typing import get_type_hints

    from fast_agent.session import (
        trace_export_atif,
        trace_export_codex,
        trace_export_common,
        trace_export_models,
        trace_exporter,
    )

    for module in (
        trace_export_common,
        trace_export_models,
        trace_exporter,
        trace_export_atif,
        trace_export_codex,
    ):
        for _, member in inspect.getmembers(module):
            if getattr(member, "__module__", None) != module.__name__:
                continue
            if inspect.isclass(member) or inspect.isfunction(member):
                get_type_hints(member)
                if inspect.isclass(member):
                    for _, method in inspect.getmembers(member, predicate=inspect.isfunction):
                        get_type_hints(method)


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

    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    repeated = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello Alice")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="hello Alice")],
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]
    save_json(repeated, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )

    result = SessionTraceExporter(
        session_manager=manager,
        privacy_sanitizer=_CountingSanitizer(),
    ).export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=tmp_path / "atif-private.json",
            format="atif",
            privacy_filter=True,
        )
    )

    assert calls == 1
    assert result.redaction is not None
    assert result.redaction.total == 2
    assert result.redaction.by_label == {"private_person": 2}
    assert result.redaction.elapsed is None


def test_trace_export_models_cold_import_and_type_hints_in_fresh_interpreter() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from typing import get_type_hints; "
                "from fast_agent.session import ExportRequest, ResolvedSessionExport; "
                "assert 'target' in get_type_hints(ExportRequest); "
                "assert 'history' in get_type_hints(ResolvedSessionExport)"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("trailing_json", ["null", "[]"])
def test_trailing_non_object_usage_payload_preserves_atif_vs_codex_selection(
    tmp_path: Path,
    trailing_json: str,
) -> None:
    usage_payload = {
        "schema": "fast-agent.usage/v2",
        "provider_attempts": [
            {
                "provider": "codexresponses",
                "usage_schema": "openai-responses",
                "model": "gpt-5.3-codex",
                "prompt": {"total": 25, "cache_read": 4, "cache_write": 0},
                "completion": {"total": 5, "reasoning": 1},
                "raw_usage": {},
            }
        ],
    }
    messages = [
        PromptMessageExtended(
            role="user",
            content=[TextContent(type="text", text="hello")],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="done")],
            channels={
                FAST_AGENT_USAGE: [
                    TextContent(type="text", text=json.dumps(usage_payload)),
                    TextContent(type="text", text=trailing_json),
                ]
            },
            stop_reason=LlmStopReason.END_TURN,
        ),
    ]

    trajectory = build_atif_trajectory(
        AtifRunSource(
            session_id="2604201303-x5MNlH",
            agent_name="dev",
            model_name="gpt-5.3-codex",
            provider="codexresponses",
            history=messages,
            message_timestamps=(None, None),
        )
    )
    assert trajectory.steps[1].metrics is None
    assert trajectory.final_metrics is not None
    assert trajectory.final_metrics.total_prompt_tokens is None
    assert trajectory.final_metrics.extra is not None
    assert trajectory.final_metrics.extra["llm_usage_observed_call_count"] == 0
    assert trajectory.final_metrics.extra["llm_usage_calls_complete"] is False

    manager = _build_manager(tmp_path)
    session_id = "2604201303-x5MNlH"
    session_dir = manager.base_dir / session_id
    session_dir.mkdir(parents=True)
    save_json(messages, str(session_dir / "history_dev.json"))
    _write_session_snapshot(
        session_dir,
        session_id=session_id,
        active_agent="dev",
        agents={"dev": SessionAgentSnapshot(history_file="history_dev.json")},
    )
    codex_path = tmp_path / "trace.jsonl"
    SessionTraceExporter(session_manager=manager).export(
        ExportRequest(
            target=session_dir,
            agent_name="dev",
            output_path=codex_path,
            format="codex",
        )
    )
    records = [json.loads(line) for line in codex_path.read_text(encoding="utf-8").splitlines()]
    token_events = [
        record["payload"]
        for record in records
        if record["type"] == "event_msg" and record["payload"].get("type") == "token_count"
    ]
    assert len(token_events) == 1
    assert token_events[0]["info"]["last_token_usage"]["input_tokens"] == 25
