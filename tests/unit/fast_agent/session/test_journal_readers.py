"""Ordinary session readers consume journal roots, never legacy sidecars."""

from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import TYPE_CHECKING

import pytest
from mcp_types import TextContent

from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    FAST_AGENT_SYNTHETIC_FINAL_CHANNEL,
    FAST_AGENT_USAGE,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageReport,
    UsageSchema,
)
from fast_agent.mcp.prompt import Prompt
from fast_agent.privacy.sanitizer import RedactionSpan, SanitizedText
from fast_agent.session.formatting import format_session_entries
from fast_agent.session.inspection import inspect_session
from fast_agent.session.journal import application, retention
from fast_agent.session.journal.conversation import Objects, observed, started
from fast_agent.session.journal.messages import encode_messages
from fast_agent.session.journal.records import Batch, Initialized, Revised, Root
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.snapshot import SessionAgentSnapshot, SessionChildLinkSnapshot
from fast_agent.session.subagent_runs import collect_subagent_attempts
from fast_agent.session.trace_export_atif import (
    AtifRunSource,
    build_atif_trajectory,
    live_export_history,
    write_atif_trajectory,
)
from fast_agent.session.trace_export_errors import (
    SessionExportAgentNotFoundError,
    SessionExportAmbiguousAgentError,
    SessionExportReadError,
    SessionExportWriteError,
)
from fast_agent.session.trace_export_models import ExportRequest
from fast_agent.session.trace_exporter import SessionTraceExporter

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.session.journal.records import Cause
    from fast_agent.session.journal.storage import Journal

pytestmark = pytest.mark.skipif(os.name != "posix", reason="local POSIX journal")


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SessionManager]:
    monkeypatch.delenv("FAST_AGENT_SESSION_FORMAT", raising=False)
    manager = SessionManager(
        cwd=tmp_path, home_override=tmp_path / "home", respect_env_override=False
    )
    try:
        yield manager
    finally:
        manager.close()


@pytest.fixture
def journal(manager: SessionManager) -> Journal:
    journal = manager.create_session().journal
    assert journal is not None
    return journal


def _publish(journal: Journal, **agents: list[PromptMessageExtended]) -> None:
    profile = application.profile(journal.snapshot)
    profile.metadata.title = "hidden-title"
    profile.continuation.agents["configured"] = SessionAgentSnapshot()
    objects = Objects()
    events = []
    for name, messages in agents.items():
        profile.continuation.agents[name] = SessionAgentSnapshot(journal=True)
        root = Root(messages=encode_messages(messages, objects.put))
        events.append(Initialized(agent=name, revision="start", root=root))
    application.publish(journal, profile, events, objects)


def _revise(
    journal: Journal,
    event: Cause,
    messages: list[PromptMessageExtended],
    *,
    turn: str | None = None,
) -> None:
    objects = Objects()
    revision = Revised(
        cursor=journal.view.cursor("main"),
        revision=event,
        cause=event,
        turn=turn,
        root=Root(messages=encode_messages(messages, objects.put)),
    )
    journal.commit_sync(
        Batch(instance=journal.view.instance, events=(revision,)), tuple(objects.data.values())
    )


def test_plugin_inspection_pins_selected_context(journal: Journal, tmp_path: Path) -> None:
    _publish(journal, main=[Prompt.user("original")], other=[Prompt.user("other")])
    path = journal.snapshot.path
    before = inspect_session(path, workspace=tmp_path)
    assert before.version == 9
    assert before.instance == journal.snapshot.manifest.instance
    assert before.snapshot.session_id == journal.session_id
    assert set(before.agent_names) == {"main", "other"}
    with pytest.raises(ValueError, match="no saved history"):
        before.messages("configured")
    with pytest.raises(ValueError, match="workspace"):
        inspect_session(path, workspace=path.parent)

    branch = [Prompt.user("original"), Prompt.user("new input")]
    _revise(journal, "prompt", branch, turn="new")
    assert [m.first_text() for m in before.messages("main")] == ["original"]
    after = inspect_session(path)
    assert [m.first_text() for m in after.messages("main")] == ["original", "new input"]
    assert [m.first_text() for m in after.messages("other")] == ["other"]


@pytest.mark.asyncio
async def test_plugin_cannot_delete_a_replacement(manager: SessionManager) -> None:
    first = manager.create_session()
    sid = first.session_id
    original = inspect_session(first.directory)
    await first.close_cleanly()
    assert manager.delete_session_result(sid, expected_instance=original.instance).deleted

    replacement = manager.create_session_with_id(sid)
    current = inspect_session(replacement.directory)
    await replacement.close_cleanly()
    assert current.instance != original.instance
    stale = manager.delete_session_result(sid, expected_instance=original.instance)
    assert stale.status == "not_found"
    assert inspect_session(replacement.directory).instance == current.instance


def _summary() -> PromptMessageExtended:
    summary = Prompt.user("summary-only")
    summary.channels = {
        FAST_AGENT_COMPACTION_CHANNEL: [
            TextContent(type="text", text='{"archive_file":"missing.json"}')
        ]
    }
    return summary


def _legacy_trajectory(path: Path) -> None:
    folder = path / "trajectories"
    folder.mkdir(exist_ok=True)
    payload = {
        "session_id": path.name,
        "messages": [Prompt.assistant("hidden-child").model_dump(mode="json")],
    }
    (folder / "child.json").write_text(json.dumps(payload))


class _Mask:
    model_info = None

    def sanitize_text(self, text: str) -> SanitizedText:
        start = text.find("Alice")
        if start == -1:
            return SanitizedText(text)
        return SanitizedText(
            text.replace("Alice", "MASKED"), (RedactionSpan("person", start, start + 5),)
        )


@pytest.mark.parametrize("format", ["atif", "codex"])
def test_export_only_selected_dialogue(
    manager: SessionManager, journal: Journal, tmp_path: Path, format: str
) -> None:
    selected = [Prompt.user("hello Alice"), Prompt.assistant("selected-answer")]
    _publish(journal, main=selected, other=[Prompt.user("hidden-agent")])
    path = journal.snapshot.path
    _legacy_trajectory(path)

    branch = [*selected, Prompt.user("hidden-branch")]
    _revise(journal, "prompt", branch, turn="displaced")
    _revise(journal, "completed", [*branch, Prompt.assistant("hidden-reply")], turn="displaced")
    rewind = journal.view.rewind("main", "displaced")
    journal.commit_sync(Batch(instance=journal.view.instance, events=(rewind,)))
    _revise(journal, "compact", [_summary()])

    profile = application.read_profile(path)
    compact = format_session_entries([profile], None, mode="compact")[0]
    assert "2 agents: main, other" in compact and "empty" not in compact
    assert "Histories: 2" in format_session_entries([profile], None, mode="verbose")[-1]

    output = tmp_path / "trace"
    exporter = SessionTraceExporter(session_manager=manager, privacy_sanitizer=_Mask())
    request = ExportRequest(path, "main", output, format=format, privacy_filter=True)
    with pytest.raises(SessionExportAmbiguousAgentError, match="main, other"):
        exporter.export(replace(request, agent_name=None))
    with pytest.raises(SessionExportAgentNotFoundError):
        exporter.export(replace(request, agent_name="configured"))
    target = "latest" if format == "atif" else journal.session_id
    result = exporter.export(replace(request, target=target))
    text = output.read_text()
    assert result.redaction and result.redaction.total > 0
    assert "MASKED" in text and "selected-answer" in text
    assert "Alice" not in text and "hidden-" not in text and "summary-only" not in text


@pytest.mark.parametrize("change", ["content", "replace-time", "remove-time", "edit"])
def test_repacked_export_does_not_reveal_pre_edit_history(journal: Journal, change: str) -> None:
    from datetime import timedelta

    from fast_agent.session.journal.catalog import Pinned
    from fast_agent.session.journal.export import resolve_saved

    kept = Prompt.user("retained").ensure_timestamp()
    _publish(journal, main=[Prompt.user("hidden"), kept])
    _revise(journal, "compact", [_summary(), kept])

    if change == "edit":
        # Even a byte-identical replacement is an explicit lineage boundary.
        _revise(journal, "edit", [_summary(), kept])
    elif change == "content":
        kept.add_text("changed")
    elif change == "replace-time":
        assert kept.timestamp is not None
        kept.timestamp += timedelta(seconds=1)
    else:
        kept.timestamp = None
    _revise(journal, "prompt", [_summary(), kept, Prompt.user("next")], turn="next")

    output = resolve_saved(Pinned(journal.snapshot, "main"))
    assert output.history == [Prompt.user("summary-only"), kept, Prompt.user("next")]


@pytest.mark.asyncio
async def test_export_refuses_busy_or_protected_targets(
    manager: SessionManager, journal: Journal, tmp_path: Path
) -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.tool_agent import ToolAgent

    agent = ToolAgent(AgentConfig("main"))
    try:
        agent.load_message_history([Prompt.user("safe"), Prompt.assistant("saved answer")])
        await manager.save_current_session(agent, checkpoint=True)
    finally:
        await agent.shutdown()
    path = journal.snapshot.path
    manifest = path / "session.json"
    before = manifest.read_bytes()
    alias = tmp_path / "output"
    alias.symlink_to(manifest)
    exporter = SessionTraceExporter(session_manager=manager)
    request = ExportRequest(manifest, None, alias)
    with pytest.raises(SessionExportWriteError):
        exporter.export(request)
    assert manifest.read_bytes() == before
    output = tmp_path / "new"
    with retention.exclusive(path), pytest.raises(SessionExportReadError):
        exporter.export(replace(request, output_path=output))
    assert not output.exists()
    exporter.export(replace(request, output_path=output))
    assert "saved answer" in output.read_text()


def test_explicit_path_cannot_redirect_a_journal_read(
    manager: SessionManager, journal: Journal, tmp_path: Path
) -> None:
    _publish(journal, main=[Prompt.user("not for this request")])
    path = journal.snapshot.path
    alias = manager.base_dir / "another-session"
    alias.mkdir(mode=0o700)
    manifest = alias / "session.json"
    manifest.symlink_to(path / "session.json")
    output = tmp_path / "trace"
    with pytest.raises(SessionExportReadError):
        SessionTraceExporter(session_manager=manager).export(ExportRequest(manifest, None, output))

    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    other = SessionManager(
        cwd=other_cwd, home_override=manager.home_dir, respect_env_override=False
    )
    try:
        with pytest.raises(SessionExportReadError, match="workspace"):
            SessionTraceExporter(session_manager=other).export(ExportRequest(path, None, output))
    finally:
        other.close()
    assert not output.exists()


def test_live_atif_does_not_read_journal_sidecars(journal: Journal) -> None:
    path = journal.snapshot.path
    _legacy_trajectory(path)
    history = live_export_history([_summary()], None, path, "main")
    source = AtifRunSource(journal.session_id, "main", None, None, history, (None,), path)
    trajectory = build_atif_trajectory(source)
    assert trajectory.steps[0].message == "summary-only"
    assert not trajectory.subagent_trajectories
    standalone = replace(
        source,
        history=[Prompt.user("standalone")],
        parent_session_dir=None,
        child_trajectory_dir=path / "trajectories",
    )
    assert not build_atif_trajectory(standalone).subagent_trajectories
    with pytest.raises(ValueError, match="journal store"):
        write_atif_trajectory(trajectory, path / "session.json")


@pytest.mark.parametrize("sid", ["2612091542-a1b2c3", "a1b2c3d4e5f67890abcdef0123456789"])
def test_live_subagent_id_is_not_a_store_address(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sid: str
) -> None:
    from rich.style import Style

    from fast_agent.ui.live.model import SubagentGroupItem, SubagentRow
    from fast_agent.ui.live.renderers import render_subagent_group_parts

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".fast-agent" / "sessions" / sid).mkdir(parents=True)
    row = SubagentRow(row_id="worker", state="completed", child_session_id=sid)
    group = SubagentGroupItem(item_id="group", turn_id="turn", rows={"worker": row})
    receipt = render_subagent_group_parts(group, cols=120, no_color=False)[1]
    assert receipt.text.plain.rstrip().endswith(f"session {sid}")
    assert not any(isinstance(span.style, Style) and span.style.link for span in receipt.text.spans)
    # Preserve the existing copy command even though the receipt has no store link.
    assert receipt.copy_artifact is not None
    assert receipt.copy_artifact.content == f"fast-agent go --resume {sid}"


def test_child_usage_ledger_supersedes_selected_message_reports(manager: SessionManager) -> None:
    parent = manager.create_session()
    link = SessionChildLinkSnapshot(parent_session_id=parent.session_id, parent_agent_name="main")
    child = manager.create_child_session(parent, link)
    journal = child.journal
    assert journal is not None
    attempt = TurnUsage(
        provider=Provider.OPENAI,
        usage_schema=UsageSchema.OPENAI_CHAT,
        model="offline",
        prompt=PromptTokenUsage(total=10),
        completion=CompletionTokenUsage(total=5),
        cost_usd=0.1,
    )
    reply = Prompt.assistant("reply")
    usage = UsageReport(provider_attempts=[attempt]).model_dump_json(by_alias=True)
    reply.channels = {FAST_AGENT_USAGE: [TextContent(type="text", text=usage)]}
    synthetic = Prompt.assistant("passthrough")
    synthetic.channels = {
        **reply.channels,
        FAST_AGENT_SYNTHETIC_FINAL_CHANNEL: [TextContent(type="text", text="copy")],
    }
    _publish(journal, helper=[Prompt.user("question"), reply, synthetic])

    def costs() -> list[float | None]:
        return [item.cost_usd for item in collect_subagent_attempts(parent, {"main"})["main"]]

    assert costs() == [0.1]
    objects = Objects()
    actual = [attempt.model_copy(update={"cost_usd": n}) for n in (0.2, 0.3)]
    events = observed(started(journal.view.cursor("helper")), actual, objects, admitted=False)
    journal.commit_sync(
        Batch(instance=journal.view.instance, events=events), tuple(objects.data.values())
    )
    assert costs() == [0.2, 0.3]
