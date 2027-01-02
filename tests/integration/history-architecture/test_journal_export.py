"""Saved exports use one verified journal lineage, never the live owner or v8."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from mcp_types import ImageContent, TextContent

from fast_agent.constants import FAST_AGENT_COMPACTION_CHANNEL
from fast_agent.mcp.prompt import Prompt
from fast_agent.ptc.runtime import ProgrammaticToolRuntime
from fast_agent.session.journal import catalog
from fast_agent.session.journal.conversation import Objects
from fast_agent.session.journal.export import export_saved
from fast_agent.session.journal.legacy import Baseline
from fast_agent.session.journal.records import Titled
from fast_agent.session.journal.runtime import LocalSession
from fast_agent.types import LlmStopReason
from tests.support.journal import scripted_agent, scripted_session

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.trace_export_models import ExportFormat, ExportResult


pytest.importorskip("pydantic_monty")
pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio,
    pytest.mark.skipif(os.name != "posix", reason="local journal"),
]


def _assert_dialogue(result: ExportResult, users: list[str], calls: int) -> str:
    text = result.output_path.read_text()
    assert result.output_path.stat().st_mode & 0o077 == 0
    if result.format == "atif":
        trace = json.loads(text)
        assert trace["schema_version"] == "ATIF-v1.8"
        assert trace["session_id"] == result.session_id
        assert not trace.get("subagent_trajectories")
        steps = trace["steps"]
        assert len(steps) == result.record_count
        assert [s["message"] for s in steps if s["source"] == "user"] == users
        assert [s["llm_call_count"] for s in steps if s["source"] == "agent"] == [1] * calls
        metrics = trace["final_metrics"]
        assert metrics["total_prompt_tokens"] == calls * 10
        assert metrics["total_completion_tokens"] == calls * 2
        assert metrics["total_cost_usd"] == pytest.approx(calls * 0.01)
    else:
        rows = [json.loads(line) for line in text.splitlines()]
        assert len(rows) == result.record_count
        assert rows[0]["type"] == "session_meta"
        assert rows[0]["payload"]["id"] == result.session_id
        events = [r["payload"] for r in rows if r["type"] == "event_msg"]
        assert [e["message"] for e in events if e["type"] == "user_message"] == users
        counts = [e["info"]["total_token_usage"] for e in events if e["type"] == "token_count"]
        assert len(counts) == calls
        assert counts[-1]["total_tokens"] == calls * 12
    return text


@pytest.mark.parametrize("fmt", ["atif", "codex"])
async def test_export_pins_lineage_and_previews_sibling_without_checkout(
    workspace: Path, fmt: ExportFormat
) -> None:
    private = Prompt.assistant(
        "hidden-reply",
        ImageContent(type="image", mime_type="image/png", data="aGlkZGVu"),
        stop_reason=LlmStopReason.END_TURN,
    )
    helper = '@persist\ndef twice(n: int): return n * 2\nawait store("hidden-key", 21)'
    async with scripted_session(
        workspace,
        None,
        helper,
        private,
        None,
        Prompt.assistant("hidden-summary"),
        "6 * 7",
        None,
        None,
    ) as (live, llm):
        await live.send("shared")
        await live.send("hidden-prompt")
        await live.send("hidden-tail")
        await live.compact(keep_turns=1)
        await live.publish((Titled(title="unscoped-title"),), Objects())
        assert await live.rewind(2) == "hidden-prompt"
        await live.send("alternative")
        pinned = catalog.read(workspace / ".fast-agent", live.session_id)
        assert pinned.cursor.branch == "b2"
        await live.switch("b1")
        await live.send("after-pin")

        # Same provider call ID as the real tool on *both* branches. This
        # unverified file cannot establish a parent invocation.
        directory = live.snapshot.path / "trajectories"
        directory.mkdir()
        (directory / "decoy.json").write_text(
            json.dumps(
                {
                    "session_id": live.session_id,
                    "parent_tool_call_id": "call",
                    "messages": [
                        {"role": "assistant", "content": [{"type": "text", "text": "decoy"}]}
                    ],
                }
            )
        )
        before = live.snapshot
        with (
            patch.object(ProgrammaticToolRuntime, "execute", side_effect=AssertionError),
            patch(
                "fast_agent.session.journal.conversation.decode_sandbox", side_effect=AssertionError
            ),
        ):
            result = export_saved(pinned, workspace / "selected", format=fmt)
            preview = export_saved(pinned, workspace / "preview", format=fmt, branch="b1")

        assert live.snapshot == before and llm.calls == 8
        assert result.format == preview.format == fmt
        assert result.session_id == preview.session_id == live.session_id
        assert result.agent_name == preview.agent_name == live.name
        selected = _assert_dialogue(result, ["shared", "alternative"], 3)
        sibling = _assert_dialogue(preview, ["shared", "hidden-prompt", "hidden-tail"], 4)
        assert "6 * 7" in selected and "6 * 7" not in sibling
        assert "hidden-" not in selected and "hidden-reply" in sibling
        assert "aGlkZGVu" not in selected and "aGlkZGVu" in sibling
        for token in ("decoy", "unscoped-title", "hidden-summary", "after-pin", str(workspace)):
            assert token not in selected and token not in sibling


async def test_nested_compactions_preserve_executed_turns_exactly_once(workspace: Path) -> None:
    async with scripted_session(workspace, *([None] * 7)) as (live, _):
        await live.send("first")
        await live.send("repeat")
        await live.compact(keep_turns=1)
        await live.send("repeat")
        await live.send("fourth")
        await live.compact(keep_turns=1)
        await live.send("last")
        sid = live.session_id
    pinned = catalog.read(workspace / ".fast-agent", sid)
    users = ["first", "repeat", "repeat", "fourth", "last"]
    for result in (
        export_saved(pinned, workspace / "trace.json"),
        export_saved(pinned, workspace / "trace.jsonl", format="codex"),
    ):
        text = _assert_dialogue(result, users, 5)
        assert "COMPACTED HISTORY" not in text


async def test_baseline_keeps_visible_context_but_does_not_resolve_archive_paths(
    workspace: Path,
) -> None:
    checkpoint = Prompt.user("visible summary")
    checkpoint.channels = {
        FAST_AGENT_COMPACTION_CHANNEL: [
            TextContent(
                type="text",
                text=json.dumps({"archive_file": "../private.json", "summary_request": "hidden"}),
            )
        ]
    }
    baseline = Baseline(
        agent="coder",
        version=8,
        messages=[checkpoint, Prompt.user("retained"), Prompt.assistant("answer")],
        store=None,
        bindings=None,
        stripped=False,
    )
    home = workspace / ".fast-agent"
    async with (
        scripted_agent() as (agent, _),
        LocalSession.create(home, agent, workspace=workspace, baseline=baseline) as live,
    ):
        pinned = catalog.pin(live.snapshot)
    result = export_saved(pinned, workspace / "baseline.json")
    text = result.output_path.read_text()
    assert [s["message"] for s in json.loads(text)["steps"]] == [
        "visible summary",
        "retained",
        "answer",
    ]
    assert "hidden" not in text and "private.json" not in text


@pytest.mark.parametrize("fmt", ["atif", "codex"])
async def test_folded_polls_cannot_be_exported_as_complete_visible_usage(
    workspace: Path, fmt: ExportFormat
) -> None:
    from tests.unit.fast_agent.session.journal.test_migrate import _folded_polls

    messages = _folded_polls("completed")
    baseline = Baseline("coder", 8, messages, None, None, False)
    home = workspace / ".fast-agent"
    async with (
        scripted_agent() as (agent, llm),
        LocalSession.create(home, agent, workspace=workspace, baseline=baseline) as live,
    ):
        assert len(live.view.attempts) == 7
        pinned = catalog.pin(live.snapshot)
        output = workspace / "export" / "trace"
        with pytest.raises(ValueError, match="folded"):
            export_saved(pinned, output, format=fmt)
        assert not output.parent.exists()
        assert pinned.messages() == messages and llm.calls == 0


async def test_export_cannot_replace_journal_or_other_files(workspace: Path) -> None:
    async with scripted_session(workspace, None) as (live, _):
        await live.send("one")
        await live.rewind(1)
        pinned = catalog.pin(live.snapshot)
        path = live.snapshot.path
    output = workspace / "trace"
    with pytest.raises(ValueError, match="no journal messages"):
        export_saved(pinned, output)
    with pytest.raises(ValueError, match="unknown branch"):
        export_saved(pinned, output, branch="b")
    assert not output.exists()

    manifest = path / "session.json"
    before = manifest.read_bytes()
    alias = workspace / "journal-link"
    alias.symlink_to(path, target_is_directory=True)
    for target in (manifest, alias / "trace"):
        with pytest.raises(ValueError, match="outside"):
            export_saved(pinned, target, branch="b1")
    assert not (path / "trace").exists()
    output.symlink_to(manifest)
    with pytest.raises(FileExistsError):
        export_saved(pinned, output, branch="b1")
    assert output.is_symlink() and manifest.read_bytes() == before
    output.unlink()
    output.write_text("existing")
    with pytest.raises(FileExistsError):
        export_saved(pinned, output, branch="b1", format="codex")
    assert output.read_text() == "existing"
