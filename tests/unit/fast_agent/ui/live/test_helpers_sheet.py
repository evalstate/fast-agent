"""Contract and behavior tests for HelpersSheet, /helpers syntax highlighting, and /tools jump."""

from __future__ import annotations

import os
import stat
from types import SimpleNamespace
from typing import Any

import pytest

from fast_agent.commands.context import StaticAgentProvider
from fast_agent.commands.renderers.command_markdown import render_command_outcome_markdown
from fast_agent.commands.results import CommandMessage, CommandOutcome
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.ptc import ProgrammaticToolRuntime
from fast_agent.ptc.helper_history import HelperCell, HelperHistory
from fast_agent.ptc.stored_exec import describe_helper
from fast_agent.ui.live.clipboard import copy_text_with_fallback_file
from fast_agent.ui.live.command_io import (
    LiveCommandIO,
    LiveSlashOutcome,
    _run_live_tool_sheet,
    dispatch_live_slash_command,
)
from fast_agent.ui.live.helpers_sheet import HelpersSheet
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet, ToolSheetFollowup
from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent
from fast_agent.ui.live.slash_policy import classify_live_slash_input
from fast_agent.ui.tool_capabilities import ToolCapabilityModel, ToolEntry, ToolGroup


def _sample_tool_model() -> ToolCapabilityModel:
    entry = ToolEntry(
        tier="searchable",
        name="fetch_doc",
        python_name="fetch_doc",
        source="docs",
        description="Fetch a doc",
        stub="async def fetch_doc(id: str) -> str: ...",
        stub_tokens=20,
        context_tokens=0,
        seen=False,
        deferred=True,
        discovered=False,
        in_draft=False,
    )
    return ToolCapabilityModel(
        groups=(ToolGroup(key="docs", kind="mcp", entries=(entry,)),),
        surface_tokens=0,
        searchable_tokens=20,
        code_tool="exec_sandbox",
    )


def _seed_history() -> HelperHistory:
    history = HelperHistory()
    history.native_saved(
        HelperCell(1, "claude-opus"),
        name="run",
        source="async def run(n: int) -> int:\n\treturn n * 2",
        signature="async run(n: int)",
        revision="a" * 64,
    )
    history.native_saved(
        HelperCell(2, "claude-opus"),
        name="run",
        source="async def run(n: int) -> int:\n\treturn n * 3",
        signature="async run(n: int)",
        revision="b" * 64,
    )
    history.native_entries(HelperCell(3, "claude-opus"), "run", "b" * 64, 4, cell_ok=True)
    history.written(
        "stored_run",
        describe_helper("def run(x: int) -> int:\n    return x + 1"),
        HelperCell(4, "gpt-5"),
    )
    return history


def test_command_message_language_in_markdown_and_live_renderers() -> None:
    # Markdown renderer: explicit language vs default empty fence
    py_out = CommandOutcome()
    py_out.add_message("def f():\n    return 1", verbatim=True, language="python")
    md_py = render_command_outcome_markdown(py_out, heading="helpers")
    assert "```python\ndef f():" in md_py

    default_out = CommandOutcome()
    default_out.add_message("plain listing", verbatim=True)
    md_default = render_command_outcome_markdown(default_out, heading="helpers")
    assert "```\nplain listing\n```" in md_default

    # LiveCommandIO._append_to_store: explicit language vs default "markdown"
    store = SessionActivityStore()
    io = LiveCommandIO(store=store, agent_name="main")
    io._append_to_store(CommandMessage("def f():\n    return 1", verbatim=True, language="python"))
    io._append_to_store(CommandMessage("--- a\n+++ b", verbatim=True, language="diff"))
    io._append_to_store(CommandMessage("plain text", verbatim=True))

    prose = "\n".join(
        getattr(item, "markdown_text", "")
        for turn in store.turns
        for item in turn.items
        if hasattr(item, "markdown_text")
    )
    assert "```python\ndef f():" in prose
    assert "```diff\n--- a" in prose
    assert "```markdown\nplain text" in prose


@pytest.mark.asyncio
async def test_handle_helpers_sets_language_for_show_and_diff_only() -> None:
    sandbox = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    sandbox.model_tools([])
    try:
        src1 = "def run(n: int) -> int:\n    return n * 2"
        src2 = "def run(n: int) -> int:\n    return n * 3"
        sandbox.store.helpers.native_saved(
            HelperCell(1, "m"), name="run", source=src1, signature="run(n: int)", revision="a" * 64
        )
        sandbox.store.helpers.native_saved(
            HelperCell(2, "m"), name="run", source=src2, signature="run(n: int)", revision="b" * 64
        )
        provider = StaticAgentProvider(
            {"main": SimpleNamespace(ptc_enabled=True, ptc_store=sandbox.store)}
        )

        async def run_cmd(line: str) -> list[CommandMessage]:
            msgs: list[CommandMessage] = []
            await dispatch_live_slash_command(
                line,
                prompt_provider=provider,
                current_agent="main",
                available_agents=["main"],
                io=LiveCommandIO(settings=Settings(), emit_callback=msgs.append),
            )
            return msgs

        show_msgs = await run_cmd("/helpers show run")
        assert len(show_msgs) == 1
        assert show_msgs[0].language == "python"
        assert show_msgs[0].plain_text() == src2

        diff_msgs = await run_cmd("/helpers diff run")
        assert len(diff_msgs) == 1
        assert diff_msgs[0].language == "diff"

        list_msgs = await run_cmd("/helpers list")
        assert len(list_msgs) == 1
        assert list_msgs[0].language is None

        log_msgs = await run_cmd("/helpers log")
        assert len(log_msgs) == 1
        assert log_msgs[0].language is None

        # Bindings-only change should not be fenced as diff
        sandbox.store.helpers.native_saved(
            HelperCell(3, "m"), name="run", source=src2, signature="run(n: int)", revision="c" * 64
        )
        bindings_msgs = await run_cmd("/helpers diff run")
        assert bindings_msgs[0].language is None
        assert "bindings changed" in bindings_msgs[0].plain_text()
    finally:
        await sandbox.close()


def test_slash_policy_for_helpers_mid_turn() -> None:
    assert classify_live_slash_input("/helpers", is_turn_active=True) == "IMMEDIATE"
    for cmd in (
        "/helpers list",
        "/helpers show run",
        "/helpers log",
        "/helpers log run",
        "/helpers diff run",
        "/helpers export",
        "/helpers --help",
    ):
        assert classify_live_slash_input(cmd, is_turn_active=True) == "DEFER"
        assert classify_live_slash_input(cmd, is_turn_active=False) == "IMMEDIATE"


@pytest.mark.asyncio
async def test_live_dispatch_opens_sheet_for_bare_helpers_only() -> None:
    history = _seed_history()
    store = SimpleNamespace(helpers=history)
    provider = StaticAgentProvider(
        {
            "main": SimpleNamespace(ptc_enabled=True, ptc_store=store),
            "empty": SimpleNamespace(
                ptc_enabled=True, ptc_store=SimpleNamespace(helpers=HelperHistory())
            ),
            "off": SimpleNamespace(ptc_enabled=False),
        }
    )

    opened: list[Any] = []

    async def fake_run_sheet(sheet: Any) -> Any:
        opened.append(sheet)
        return None

    # Bare /helpers opens HelpersSheet
    io = LiveCommandIO(settings=Settings(), run_sheet_callback=fake_run_sheet)
    res = await dispatch_live_slash_command(
        "/helpers",
        prompt_provider=provider,
        current_agent="main",
        available_agents=["main", "empty", "off"],
        io=io,
    )
    assert res.handled and len(opened) == 1 and isinstance(opened[0], HelpersSheet)

    # Code mode on with 0 helpers still opens HelpersSheet
    opened.clear()
    await dispatch_live_slash_command(
        "/helpers",
        prompt_provider=provider,
        current_agent="empty",
        available_agents=["main", "empty", "off"],
        io=io,
    )
    assert len(opened) == 1 and isinstance(opened[0], HelpersSheet)
    empty_frame = opened[0].frame()
    assert empty_frame.empty_message == "no helpers yet"
    assert "store()" in empty_frame.status

    # /helpers list stays text even with a sheet host
    opened.clear()
    msgs: list[CommandMessage] = []
    io_with_emit = LiveCommandIO(
        settings=Settings(),
        emit_callback=msgs.append,
        run_sheet_callback=fake_run_sheet,
    )
    await dispatch_live_slash_command(
        "/helpers list",
        prompt_provider=provider,
        current_agent="main",
        available_agents=["main", "empty", "off"],
        io=io_with_emit,
    )
    assert not opened
    assert msgs and "Session helpers" in msgs[0].plain_text()

    # Code mode off falls back to text (and defers mid-turn)
    opened.clear()
    msgs.clear()
    await dispatch_live_slash_command(
        "/helpers",
        prompt_provider=provider,
        current_agent="off",
        available_agents=["main", "empty", "off"],
        io=io_with_emit,
    )
    assert not opened
    assert msgs and "Code mode is off" in msgs[0].plain_text()


def test_helpers_sheet_highlights_python_and_diff_and_separates_native_vs_stored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    history = _seed_history()
    sheet = HelpersSheet(lambda: history, session_helpers=True)

    # Both native "run" and stored "run" appear with section headings
    frame = sheet.frame(cols=120)
    assert [row.key for row in frame.rows] == ["native:run", "stored:stored_run"]
    assert frame.rows[0].section == "Session helpers"
    assert frame.rows[1].section == "Stored helpers"
    assert frame.detail is not None
    # Python syntax highlighting produces style spans on the source lines
    assert any(line.spans for line in frame.detail.lines)
    assert "return n * 3" in "\n".join(line.plain for line in frame.detail.lines)

    # Tab to Diff view -> unified diff with diff highlighting
    sheet.handle(KeyEvent("tab"))
    diff_frame = sheet.frame(cols=120)
    assert diff_frame.active_tab == 1
    assert diff_frame.detail is not None
    diff_lines = [line.plain for line in diff_frame.detail.lines]
    assert any(line.startswith("-") and "return n * 2" in line for line in diff_lines)
    assert any(line.spans for line in diff_frame.detail.lines)

    # Tab to Log view -> full lineage for native "run" (both revisions, not stored_run)
    sheet.handle(KeyEvent("tab"))
    log_frame = sheet.frame(cols=120)
    assert log_frame.active_tab == 2
    assert log_frame.detail is not None
    log_plain = "\n".join(line.plain for line in log_frame.detail.lines)
    assert "aaaaaaaaaa" in log_plain
    assert "bbbbbbbbbb" in log_plain
    assert "stored_run" not in log_plain

    # Move down to stored "run" -> export uses its exact full revision
    sheet.handle(KeyEvent("down"))
    stored_rev = next(r for r in history.current() if not r.summary.native)
    step = sheet.handle(KeyEvent("ctrl_e"))
    assert step.done is True
    assert step.result == f"/helpers export run@{stored_rev.summary.revision}"


def test_helpers_sheet_anchor_survives_restore_and_clear() -> None:
    holder = {"history": HelperHistory()}
    holder["history"].written("alpha", describe_helper("def alpha():\n    return 1"), HelperCell(1))
    holder["history"].written("beta", describe_helper("def beta():\n    return 2"), HelperCell(2))

    sheet = HelpersSheet(lambda: holder["history"])
    # Move to beta
    sheet.handle(KeyEvent("down"))
    assert sheet.frame().cursor == 1
    sheet.handle(KeyEvent("shift_down"))
    assert sheet._detail_scroll > 0

    # Updating beta changes revision and re-inserts at end; cursor stays anchored on beta
    holder["history"].written("beta", describe_helper("def beta():\n    return 99"), HelperCell(3))
    frame = sheet.frame()
    assert frame.rows[frame.cursor].key == "stored:beta"
    # Revision changed, so detail scroll reset to 0
    assert sheet._detail_scroll == 0

    # Replacing HelperHistory (as SandboxStore.clear() does) is reflected immediately
    holder["history"] = HelperHistory()
    cleared = sheet.frame()
    assert cleared.rows == ()
    assert cleared.empty_message == "no helpers yet"


def test_helpers_sheet_copy_preserves_exact_source_and_fallback_file_is_0600(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = HelperHistory()
    exact_source = 'def greet() -> str:\n\treturn """a  \nb"""'
    history.native_saved(
        HelperCell(1, "claude-opus"),
        name="greet",
        source=exact_source,
        signature="greet()",
        revision="c" * 64,
    )
    sheet = HelpersSheet(lambda: history, session_helpers=True)

    # Exercise the real copy_text_with_fallback_file path (only force clipboard fallback)
    monkeypatch.setattr("fast_agent.ui.live.clipboard.copy_text_pure", lambda *_a, **_kw: False)
    sheet.handle(KeyEvent("ctrl_y"))
    status = sheet.frame().status
    assert status.startswith("saved to ")
    saved_path = status.removeprefix("saved to ")
    try:
        mode = stat.S_IMODE(os.stat(saved_path).st_mode)
        assert mode == 0o600
        with open(saved_path, encoding="utf-8") as fh:
            assert fh.read() == exact_source
    finally:
        os.unlink(saved_path)

    # Direct fallback call also preserves 0o600
    ok, msg = copy_text_with_fallback_file("secret_helper_token = 12345", label="helper source")
    assert not ok and msg.startswith("saved to ")
    other_path = msg.removeprefix("saved to ")
    try:
        assert stat.S_IMODE(os.stat(other_path).st_mode) == 0o600
    finally:
        os.unlink(other_path)


def test_helpers_sheet_filter_selects_first_match_and_hides_global_log() -> None:
    history = HelperHistory()
    for idx, name in enumerate(("fetch_a", "fetch_b", "fetch_c", "zeta"), start=1):
        history.written(name, describe_helper(f"def {name}():\n    return {idx}"), HelperCell(idx))

    sheet = HelpersSheet(lambda: history)
    # Jump to last item ("zeta"), then filter to "fetch" -> must select first match ("fetch_a")
    sheet.handle(KeyEvent("end"))
    assert sheet.frame().cursor == 3
    for ch in "fetch":
        sheet.handle(TextEvent(ch))
    filtered = sheet.frame()
    assert filtered.cursor == 0
    assert filtered.rows[0].key == "stored:fetch_a"

    # Non-matching filter on Log tab must NOT leak the global activity log
    sheet.handle(KeyEvent("tab"))
    sheet.handle(KeyEvent("tab"))
    for ch in "zzz":
        sheet.handle(TextEvent(ch))
    no_match = sheet.frame()
    assert no_match.rows == ()
    assert no_match.detail is None
    assert not any(h.key == "ctrl+y" for h in no_match.hints)


def test_helpers_sheet_export_blocked_mid_turn() -> None:
    history = _seed_history()
    sheet = HelpersSheet(lambda: history, is_turn_active=lambda: True)
    frame = sheet.frame()
    assert any(h.key == "ctrl+e" and h.verb == "after turn" for h in frame.hints)
    step = sheet.handle(KeyEvent("ctrl_e"))
    assert step.done is False
    assert "wait for active turn" in sheet.frame().status


@pytest.mark.asyncio
async def test_tool_capability_sheet_ctrl_o_jump_to_helpers() -> None:
    model = _sample_tool_model()

    # Shown & active when explore + helper_count > 0 + nothing staged
    explore = ToolCapabilitySheet(model, intent="explore", helper_count=2)
    assert any(h.key == "ctrl+o" and "helpers" in h.verb for h in explore.frame().hints)
    step = explore.handle(KeyEvent("ctrl_o"))
    assert step.done is True
    assert step.result == ToolSheetFollowup("/helpers")

    # Hidden & ignored when helper_count == 0
    no_helpers = ToolCapabilitySheet(model, intent="explore", helper_count=0)
    assert not any(h.key == "ctrl+o" for h in no_helpers.frame().hints)
    assert no_helpers.handle(KeyEvent("ctrl_o")).done is False

    # Hidden & ignored in stage intent (Alt+T)
    stage = ToolCapabilitySheet(model, intent="stage", helper_count=2)
    assert not any(h.key == "ctrl+o" for h in stage.frame().hints)
    assert stage.handle(KeyEvent("ctrl_o")).done is False

    # Hidden & ignored once user has staged a tool
    staged_explore = ToolCapabilitySheet(model, intent="explore", helper_count=2)
    staged_explore.handle(KeyEvent("space"))
    assert not any(h.key == "ctrl+o" for h in staged_explore.frame().hints)
    assert staged_explore.handle(KeyEvent("ctrl_o")).done is False

    # _run_live_tool_sheet wires ToolSheetFollowup -> actions.followup_command
    async def fake_run(_sheet: Any) -> Any:
        return ToolSheetFollowup("/helpers")

    io = LiveCommandIO(settings=Settings(), run_sheet_callback=fake_run)
    actions = LiveSlashOutcome()
    await _run_live_tool_sheet(io, explore, actions)
    assert actions.followup_command == "/helpers"
