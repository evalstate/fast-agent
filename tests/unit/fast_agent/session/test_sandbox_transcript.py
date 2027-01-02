"""Only session history retains private sandbox child output."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.history.history_exporter import HistoryExporter
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import load_messages, save_messages, to_json
from fast_agent.ptc.transcript import ChildSnapshot, SandboxResult
from fast_agent.session import SessionManager
from fast_agent.session.trace_export_models import ExportRequest
from fast_agent.session.trace_exporter import SessionTraceExporter

if TYPE_CHECKING:
    from collections.abc import Iterator

    from fast_agent.interfaces import AgentProtocol
    from fast_agent.session import Session


@pytest.fixture
def session(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[Session]:
    manager = SessionManager(
        cwd=tmp_path,
        home_override=tmp_path / ".fast-agent",
        respect_env_override=False,
        session_format=getattr(request, "param", None),
    )
    try:
        yield manager.create_session()
    finally:
        manager.close()


def _agent(messages: list[PromptMessageExtended]) -> AgentProtocol:
    return cast(
        "AgentProtocol",
        SimpleNamespace(
            name="main",
            config=AgentConfig(name="main"),
            message_history=messages,
            llm=None,
            instruction=None,
            usage_accumulator=None,
        ),
    )


def _history() -> list[PromptMessageExtended]:
    result = SandboxResult(content=[TextContent(type="text", text="visible")])
    result.meta = {FAST_AGENT_PTC_CALLS: [{"id": "s::ptc-1", "tool": "docs__get"}]}
    result.transcript = {"s::ptc-1": ChildSnapshot(text="sentinel")}
    return [
        PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "s": CallToolRequest(
                    params=CallToolRequestParams(name="execute_python", arguments={"code": "pass"})
                )
            },
        ),
        PromptMessageExtended(role="user", content=[], tool_results={"s": result}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("session", [8], indirect=True)
async def test_checkpoint_then_full_save_preserves_transcript_only_in_metadata(
    session: Session,
) -> None:
    messages = _history()
    for checkpoint in (True, False):
        path = await session.save_history(_agent(messages), checkpoint=checkpoint)
        assert path is not None
        payload = json.loads(Path(path).read_bytes())
        assert "sentinel" in json.dumps(payload["metadata"])
        assert "sentinel" not in json.dumps(payload["messages"])

        messages = load_messages(path)
        assert messages[-1].tool_results is not None
        result = messages[-1].tool_results["s"]
        assert isinstance(result, SandboxResult)
        assert result.transcript == {"s::ptc-1": ChildSnapshot(text="sentinel")}


@pytest.mark.asyncio
@pytest.mark.parametrize("session", [8], indirect=True)
async def test_public_exports_omit_restored_transcript(session: Session, tmp_path: Path) -> None:
    path = await session.save_history(_agent(_history()))
    assert path is not None
    messages = load_messages(path)
    agent = _agent(messages)

    raw = tmp_path / "raw.json"
    save_messages(messages, str(raw))
    exported = tmp_path / "export.json"
    await HistoryExporter.save(agent, str(exported), compact=True)
    external = tmp_path / "external.json"
    await session.save_history(agent, filename=str(external))
    for text in (to_json(messages), raw.read_text(), exported.read_text(), external.read_text()):
        assert "sentinel" not in text
        assert "metadata" not in json.loads(text)
        assert "visible" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("trace_format", ["atif", "codex"])
async def test_trace_export_omits_session_metadata(
    session: Session, tmp_path: Path, trace_format: str
) -> None:
    await session.save_history(_agent(_history()))
    exporter = SessionTraceExporter(session_manager=session.manager)
    result = exporter.export(
        ExportRequest(
            target=session.directory,
            agent_name="main",
            format=trace_format,
            output_path=tmp_path / "trace.json",
        )
    )
    audit = result.output_path.read_text()
    assert "visible" in audit
    assert "sentinel" not in audit
    if trace_format == "atif":
        assert "docs__get" in audit
