"""Phase 0 Track B contract & behavior tests: host seams, sheet-first routing, slash policy, completion & parser fixes."""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest

from fast_agent.command_actions.models import (
    PluginCommandActionSpec,
    PluginCommandCompletion,
    PluginCommandCompletionContext,
)
from fast_agent.ui.live.command_io import (
    LIVE_EXTRA_COMMANDS,
    LiveCommandIO,
    dispatch_live_slash_command,
)
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import (
    InputEvent,
    InteractiveSheet,
    KeyEvent,
    SheetFrame,
    SheetHint,
    SheetRow,
    SheetStep,
)
from fast_agent.ui.live.slash_policy import (
    classify_live_slash_input,
    normalize_live_command_input,
)
from fast_agent.ui.live.stream_session import StreamSession, TerminalInputParser
from fast_agent.ui.live.widgets import LiveComposer
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completion_adapter import CompletionAdapter, CompletionQuery

if TYPE_CHECKING:
    from pathlib import Path


def test_terminal_input_parser_decodes_alt_backspace_csi_arrows_and_ctrl_space() -> None:
    """Parser decodes Alt+Backspace, Alt/Ctrl arrows, and Ctrl+Space without emitting escape."""
    parser = TerminalInputParser()
    samples = [
        (b"\x1b\x7f", "alt_backspace"),
        (b"\x1b\x08", "alt_backspace"),
        (b"\x1b[127;3u", "alt_backspace"),
        (b"\x1b[1;3A", "alt_up"),
        (b"\x1b[1;3B", "alt_down"),
        (b"\x1b[1;3D", "alt_left"),
        (b"\x1b[1;3C", "alt_right"),
        (b"\x1b[1;5D", "ctrl_left"),
        (b"\x1b[1;5C", "ctrl_right"),
        (b"\x00", "ctrl_space"),
    ]
    for raw, expected in samples:
        events = parser.feed(raw)
        assert events == [KeyEvent(expected)], f"for {raw!r}: got {events!r}"


@pytest.mark.asyncio
async def test_stream_alt_backspace_deletes_word_mid_turn_without_cancelling_turn() -> None:
    """B10 hotfix: Alt+Backspace deletes one word backward mid-turn and NEVER cancels _active_turn_task."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    stream = io.StringIO()
    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()

    turn_started = asyncio.Event()
    release_turn = asyncio.Event()
    cancelled = False

    async def slow_submit(prompt: str) -> int:
        nonlocal cancelled
        turn_started.set()
        try:
            await release_turn.wait()
            return 0
        except asyncio.CancelledError:
            cancelled = True
            raise

    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=slow_submit,
        output_stream=stream,
        input_queue=input_q,
        prompt_mark_fn=lambda _c: None,
        cols=80,
        rows=24,
    )

    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.03)
        await input_q.put(b"start turn\r")
        await asyncio.wait_for(turn_started.wait(), timeout=2.0)

        # Type a draft while turn is active, then press Alt+Backspace (ESC + DEL)
        await input_q.put(b"hello world")
        await asyncio.sleep(0.03)
        assert session.buffer == "hello world"

        await input_q.put(b"\x1b\x7f")
        await asyncio.sleep(0.05)

        assert session.buffer == "hello "
        assert cancelled is False
        assert session._active_turn_task is not None
        assert not session._active_turn_task.done()

        release_turn.set()
        await asyncio.sleep(0.05)
        await input_q.put(b"\x15\x04")  # Ctrl+U clear buffer, Ctrl+D exit
        await asyncio.wait_for(run_task, timeout=2.0)
    finally:
        if not run_task.done():
            run_task.cancel()


def test_completion_adapter_shell_plain_path_cwd_multiline_and_plugin_warmup(
    tmp_path: Path,
) -> None:
    """Verify B1 (!shell), B5 (cwd sync), B6 (multiline /cmd), B7 (plugin warmup), B8 (no os.listdir hack)."""
    dir_a = tmp_path / "workspace_a"
    dir_b = tmp_path / "workspace_b"
    (dir_a / "src").mkdir(parents=True)
    (dir_a / "README.md").write_text("hi", encoding="utf-8")
    (dir_b / "beta_dir").mkdir(parents=True)

    adapter = CompletionAdapter(
        agents=["dev"],
        current_agent="dev",
        cwd=dir_a,
        live_extra_commands=LIVE_EXTRA_COMMANDS,
    )

    # 1. Plain path Tab completion (`sr` -> `src/`) works natively via AgentCompleter with requested=True, inserted=False
    path_cands, _ = adapter.query(
        CompletionQuery(text_before_cursor="sr", requested=True, inserted=False)
    )
    assert any(c.display.startswith("src") or c.text.startswith("src") for c in path_cands)

    # 2. `!shell` Tab completion works when requested=True, inserted=False
    shell_cands, _ = adapter.query(
        CompletionQuery(text_before_cursor="!cat RE", requested=True, inserted=False)
    )
    assert any("README.md" in c.text or "README.md" in c.display for c in shell_cands)

    # 3. `update_context(cwd=...)` switches path completion root cleanly
    adapter.update_context(cwd=dir_b)
    switched_cands, _ = adapter.query(
        CompletionQuery(text_before_cursor="bet", requested=True, inserted=False)
    )
    assert any("beta_dir" in c.text or "beta_dir" in c.display for c in switched_cands)

    # 4. Multiline `/tools\nli` keeps slash-command completion context with 1:1 offsets
    multi_buf = "/tools\nli"
    multi_cands, _ = adapter.query(
        CompletionQuery(text_before_cursor=multi_buf, requested=True, inserted=False)
    )
    list_cands = [c for c in multi_cands if c.text.strip() == "list"]
    assert list_cands, f"expected 'list' subcommand in {multi_cands!r}"
    cand = list_cands[0]
    assert multi_buf[cand.start : cand.end] == "li"
    new_buf, new_cur = CompletionAdapter.apply_candidate(multi_buf, len(multi_buf), [cand], 0)
    assert new_buf == "/tools\nlist "
    assert new_cur == len(new_buf)

    # 5. Plugin command async warmup (`B7`): returns True when `/plugin_cmd arg` matches a registered plugin command
    adapter._completer._current_plugin_command_spec = lambda command_name: (
        (
            PluginCommandActionSpec(
                name="myplug",
                description="dummy",
                handler="fake:run",
                completer="dummy",
            ),
            dir_a,
        )
        if command_name == "myplug"
        else None
    )
    assert adapter.needs_async_warmup("/myplug foo") is True
    assert adapter.needs_async_warmup("/myplug\nfoo") is True
    assert adapter.needs_async_warmup("/not_a_plugin foo") is False


@pytest.mark.asyncio
async def test_workbench_composer_tab_does_not_steal_focus_and_accept_preserves_undo(
    tmp_path: Path,
) -> None:
    """B4 & B9: Empty-composer Tab stays in composer; accepting a completion is undoable via Ctrl+Z."""
    (tmp_path / "src").mkdir()
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("hi", agent_name="dev")
    reducer.start_tool_call("search", {"q": "x"}, tool_use_id="t1", agent_name="dev")
    reducer.finish_tool_call("t1", result_text="done")
    reducer.append_prose("answer", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    adapter = CompletionAdapter(
        agents=["dev"],
        current_agent="dev",
        cwd=tmp_path,
        live_extra_commands=LIVE_EXTRA_COMMANDS,
    )
    app = WorkbenchApp(
        store=store,
        reducer=reducer,
        default_agent="dev",
        completion_adapter=adapter,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#live-composer", LiveComposer)
        inp = app.query_one("#composer-input")
        assert app.focused is inp

        # Pressing Tab on empty composer with cards enters transcript nav; Esc returns to composer
        await pilot.press("tab")
        await pilot.pause()
        assert app.focused is not inp
        await pilot.press("escape")
        await pilot.pause()
        assert app.focused is inp

        # Type `/to`, press Tab to complete to `/tools `, then Ctrl+Z undoes!
        composer.clear_text()
        await pilot.press("/", "t", "o")
        await pilot.pause()
        assert composer.text == "/to"

        await pilot.press("tab")
        await pilot.pause()
        assert composer.text == "/tools "

        await pilot.press("ctrl+z")
        await pilot.pause()
        assert composer.text == "/to"


@pytest.mark.asyncio
async def test_workbench_sheet_first_key_routing_delivers_priority_keys_to_sheet() -> None:
    """Sheet-first key routing: ctrl+o, ctrl+y, ctrl+d, pagedown go to the open sheet, not WorkbenchApp."""
    received_keys: list[str] = []

    class _ProbeSheet(InteractiveSheet[str | None]):
        def frame(self) -> SheetFrame:
            return SheetFrame(
                title="Probe sheet",
                rows=(SheetRow(key="a", label="Alpha"),),
                cursor=0,
                hints=(SheetHint("ctrl+o", "open"), SheetHint("esc", "close", 5)),
            )

        def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
            if isinstance(event, KeyEvent):
                received_keys.append(event.name)
                if event.name in ("ctrl_o", "ctrl_y", "ctrl_d", "pagedown"):
                    return SheetStep()
                if event.name == "escape":
                    return SheetStep(done=True, result=None)
            return None

    store = SessionActivityStore()
    app = WorkbenchApp(store=store, default_agent="dev", allow_mode_switch=True)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sheet_task = asyncio.create_task(app.run_sheet(_ProbeSheet()))
        await pilot.pause()
        assert app._open_sheet() is not None

        for key in ("ctrl+o", "ctrl+y", "ctrl+d", "pagedown"):
            await pilot.press(key)
            await pilot.pause()

        # App did NOT exit or switch mode on ctrl+o / ctrl+d
        assert app.return_value is None
        assert app._open_sheet() is not None
        assert received_keys == ["ctrl_o", "ctrl_y", "ctrl_d", "pagedown"]

        # Esc still cleanly cancels the open sheet
        await pilot.press("escape")
        await pilot.pause()
        result = await asyncio.wait_for(sheet_task, timeout=2.0)
        assert result is None
        assert app._open_sheet() is None


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("/none", "IMMEDIATE"),
        ("/minimal", "IMMEDIATE"),
        ("/calm", "IMMEDIATE"),
        ("/detail", "IMMEDIATE"),
        ("/status", "DEFER"),
        ("/tools", "IMMEDIATE"),
        ("/tools list", "DEFER"),
        ("/tools cache status", "DEFER"),
        ("/skills", "IMMEDIATE"),
        ("/skills list", "IMMEDIATE"),
        ("/skills available", "IMMEDIATE"),
        ("/skills search docker", "IMMEDIATE"),
        ("/skills registry", "IMMEDIATE"),
        ("/skills registry hf", "DEFER"),
        ("/skills help", "DEFER"),
        ("/skills add foo", "DEFER"),
        ("/skills remove foo", "DEFER"),
        ("/skills update", "DEFER"),
        ("/history show", "DEFER"),
        ("/mcp status", "IMMEDIATE"),
        ("/a2a", "IMMEDIATE"),
        ("/a2a list", "IMMEDIATE"),
        ("/compact", "DEFER"),
        ("/clear", "DEFER"),
        ("/session new", "DEFER"),
        ("/tools select", "IMMEDIATE"),
        ("/tools cache refresh", "DEFER"),
        ("/mcp connect srv", "DEFER"),
        ("!ls", "DEFER"),
        ("@other hi", "DEFER"),
        ("#other hi", "DEFER"),
        ("/custom_plugin_cmd", "DEFER"),
    ],
)
def test_classify_live_slash_input_contract(raw_text: str, expected: str) -> None:
    assert classify_live_slash_input(raw_text, is_turn_active=True) == expected
    assert classify_live_slash_input(raw_text, is_turn_active=False) == "IMMEDIATE"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command_text", "expect_immediate"),
    [
        ("/none", True),
        ("/minimal", True),
        ("/calm", True),
        ("/detail", True),
        ("/status", False),
        ("/tools", True),
        ("/history show", False),
        ("/compact", False),
        ("/clear", False),
        ("/session new", False),
        ("!ls", False),
        ("@other", False),
    ],
)
async def test_mid_turn_slash_policy_parity_between_stream_and_workbench(
    command_text: str,
    expect_immediate: bool,
) -> None:
    """Stream and Workbench apply the exact same mid-turn policy for immediate vs deferred commands."""
    # --- Stream mode ---
    s_store = SessionActivityStore()
    s_reducer = ActivityReducer(s_store)
    s_immediate: list[str] = []
    s_release = asyncio.Event()
    s_started = asyncio.Event()

    async def _s_submit(_text: str) -> int:
        s_started.set()
        await s_release.wait()
        return 0

    async def _s_immediate_handler(line: str) -> None:
        s_immediate.append(line)

    s_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        s_store,
        reducer=s_reducer,
        submit_turn=_s_submit,
        immediate_slash_handler=_s_immediate_handler,
        output_stream=io.StringIO(),
        input_queue=s_q,
        prompt_mark_fn=lambda _c: None,
        cols=80,
        rows=24,
    )
    s_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.02)
        await s_q.put(b"busy turn\r")
        await asyncio.wait_for(s_started.wait(), timeout=2.0)

        await s_q.put(command_text.encode("utf-8") + b"\r")
        await asyncio.sleep(0.05)

        if expect_immediate:
            assert s_immediate == [command_text]
            assert [q.text for q in s_store.queued_inputs] == []
        else:
            assert s_immediate == []
            assert [q.text for q in s_store.queued_inputs] == [command_text]
    finally:
        s_release.set()
        await asyncio.sleep(0.02)
        await s_q.put(b"\x04")
        if not s_task.done():
            s_task.cancel()

    # --- Workbench mode ---
    w_store = SessionActivityStore()
    w_reducer = ActivityReducer(w_store)
    w_immediate: list[str] = []
    w_release = asyncio.Event()
    w_started = asyncio.Event()

    async def _w_send(_text: str, _agent: str) -> str:
        w_started.set()
        await w_release.wait()
        return "ok"

    app = WorkbenchApp(
        store=w_store,
        reducer=w_reducer,
        send_func=_w_send,
        default_agent="dev",
        available_agents=["dev", "other"],
    )

    async def _capture_slash(raw_line: str) -> None:
        w_immediate.append(raw_line)

    app._handle_slash_command = _capture_slash

    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        app._enqueue_or_run("busy turn")
        await asyncio.wait_for(w_started.wait(), timeout=2.0)

        app.on_live_composer_submitted(LiveComposer.Submitted(command_text))
        await pilot.pause(0.05)

        if expect_immediate:
            assert w_immediate == [command_text]
            assert [q.text for q in w_store.queued_inputs] == []
        else:
            assert w_immediate == []
            assert [q.text for q in w_store.queued_inputs] == [command_text]

        w_release.set()
        await pilot.pause(0.05)


@pytest.mark.asyncio
async def test_async_plugin_warmup_is_lock_free_and_publishes_results(tmp_path: Path) -> None:
    """Blocker #1: async plugin hook on owner_loop does not deadlock update_context() and publishes results."""
    import time

    loop = asyncio.get_running_loop()
    hook_started = asyncio.Event()
    hook_calls = 0

    class _FakeProvider:
        def _agent(self, name: str | None) -> object:
            return SimpleNamespace(name=name or "dev")

    adapter = CompletionAdapter(
        agents=["dev", "other"],
        current_agent="dev",
        agent_provider=_FakeProvider(),
        cwd=tmp_path,
        owner_loop=loop,
        live_extra_commands=LIVE_EXTRA_COMMANDS,
    )

    async def _plugin_hook(
        ctx: PluginCommandCompletionContext,
    ) -> list[PluginCommandCompletion | str]:
        del ctx
        nonlocal hook_calls
        assert asyncio.get_running_loop() is loop
        hook_calls += 1
        hook_started.set()
        await asyncio.sleep(0.06)
        return ["answer"]

    adapter._completer._current_plugin_command_spec = lambda command_name: (
        (
            PluginCommandActionSpec(
                name="myplug",
                description="dummy",
                handler="fake:run",
                completer="fake:hook",
            ),
            tmp_path,
        )
        if command_name == "myplug"
        else None
    )
    adapter._completer._get_plugin_command_completer = lambda completer_spec, base_path: (
        _plugin_hook
    )

    q = CompletionQuery(text_before_cursor="/myplug a", requested=False, inserted=True)

    # 1. Successful warmup publishes result so both refresh() and subsequent query() return 'answer'
    refresh_task = asyncio.create_task(adapter.refresh(q))
    await asyncio.wait_for(hook_started.wait(), timeout=1.0)

    # Non-mutating update_context while refresh is in flight must not block for 1.5s!
    t0 = time.monotonic()
    changed_noop = adapter.update_context(
        agents=["dev", "other"], current_agent="dev", cwd=tmp_path
    )
    elapsed_noop = time.monotonic() - t0
    assert changed_noop is False
    assert elapsed_noop < 0.25

    warmed_cands, _ = await asyncio.wait_for(refresh_task, timeout=1.0)
    assert any(c.text.strip() == "answer" for c in warmed_cands)

    # Subsequent synchronous query() on the UI loop returns the published async result
    sync_cands, _ = adapter.query(q)
    assert any(c.text.strip() == "answer" for c in sync_cands)
    # Upgraded requested=True query (Tab) also sees the published async result
    tab_cands, _ = adapter.query(
        CompletionQuery(text_before_cursor="/myplug a", requested=True, inserted=False)
    )
    assert any(c.text.strip() == "answer" for c in tab_cands)

    # 2. Mutating update_context() while refresh is in flight does NOT deadlock and discards stale result
    hook_started.clear()
    refresh_task2 = asyncio.create_task(adapter.refresh(q))
    await asyncio.wait_for(hook_started.wait(), timeout=1.0)

    t1 = time.monotonic()
    changed_real = adapter.update_context(current_agent="other")
    elapsed_real = time.monotonic() - t1
    assert changed_real is True
    assert elapsed_real < 0.25

    stale_cands, stale_ghost = await asyncio.wait_for(refresh_task2, timeout=1.0)
    assert stale_cands == []
    assert stale_ghost is None
    assert hook_calls == 2


@pytest.mark.asyncio
async def test_multiline_slash_command_normalization_and_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Blocker #2: submitting completed `/tools\\nlist ` dispatches ListToolsCommand(argument='list')."""
    from fast_agent.commands.results import CommandOutcome
    from fast_agent.ui.command_payloads import ListToolsCommand
    from fast_agent.ui.live import command_io as cmd_io_mod

    assert normalize_live_command_input("/tools\nlist ") == "/tools list"
    assert normalize_live_command_input("!echo a\nb") == "!echo a\nb"
    assert normalize_live_command_input("@agent hi\nthere") == "@agent hi\nthere"
    assert normalize_live_command_input("#agent hi\nthere") == "#agent hi\nthere"
    assert normalize_live_command_input("hello\nworld") == "hello\nworld"

    seen_payloads: list[object] = []

    async def _fake_execute_payload(payload: object, **_kwargs: object) -> CommandOutcome:
        seen_payloads.append(payload)
        return CommandOutcome()

    monkeypatch.setattr(cmd_io_mod, "_execute_payload", _fake_execute_payload)

    store = SessionActivityStore()
    io_obj = LiveCommandIO(store=store, agent_name="dev")
    outcome = await dispatch_live_slash_command(
        "/tools\nlist ",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev"],
        io=io_obj,
        store=store,
    )
    assert outcome.handled is True
    assert len(seen_payloads) == 1
    assert isinstance(seen_payloads[0], ListToolsCommand)
    assert seen_payloads[0].argument == "list"


@pytest.mark.asyncio
async def test_strict_mid_turn_subcommand_whitelist_and_early_dispatch_guard() -> None:
    """Blocker #3: destructive subcommands defer mid-turn and direct dispatch_live_slash_command guards @agent."""
    for defer_cmd in (
        "/process terminate 1",
        "/process stop 1",
        "/processes terminate 1",
        "/events unsubscribe all",
        "/events subscribe foo",
        "/events list",
        "/events status",
        "/events clear",
        "/process",
        "/process list",
        "/process status",
        "/processes",
        "/processes list",
        "/tasks",
        "/tasks list",
        "/tasks status",
        "/tasks clear",
        "/tasks cancel 1",
        "/subagents",
        "/subagents list",
        "/subagents status",
        "/subagents off",
        "/subagents on",
        "/tools\nlist",
    ):
        assert classify_live_slash_input(defer_cmd, is_turn_active=True) == "DEFER", defer_cmd

    for immediate_cmd in (
        "/events",
        "/events select",
        "/mcp",
        "/mcp status",
        "/mcp list",
        "/tools\nselect",
    ):
        assert classify_live_slash_input(immediate_cmd, is_turn_active=True) == "IMMEDIATE", (
            immediate_cmd
        )

    store = SessionActivityStore()
    io_obj = LiveCommandIO(store=store, agent_name="dev")

    # Direct dispatch_live_slash_command("@other", is_turn_active=True) must defer, not switch agent
    res_at = await dispatch_live_slash_command(
        "@other",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev", "other"],
        io=io_obj,
        store=store,
        is_turn_active=True,
    )
    assert res_at.handled is True
    assert res_at.switch_agent is None
    assert "Wait for the active turn" in io_obj.emitted_messages[-1].text

    res_proc = await dispatch_live_slash_command(
        "/process terminate 1",
        prompt_provider=None,
        current_agent="dev",
        available_agents=["dev", "other"],
        io=io_obj,
        store=store,
        is_turn_active=True,
    )
    assert res_proc.handled is True
    assert "Wait for the active turn" in io_obj.emitted_messages[-1].text


@pytest.mark.asyncio
async def test_workbench_sheet_receives_keys_after_clicking_transcript_widget() -> None:
    """Blocker #4: clicking a transcript widget while a sheet is open keeps keys routed to the sheet."""
    received_keys: list[str] = []

    class _ProbeSheet(InteractiveSheet[str | None]):
        def frame(self) -> SheetFrame:
            return SheetFrame(
                title="Probe sheet",
                rows=(SheetRow(key="a", label="Alpha"),),
                cursor=0,
                hints=(SheetHint("esc", "close", 5),),
            )

        def handle(self, event: InputEvent) -> SheetStep[str | None] | None:
            if isinstance(event, KeyEvent):
                received_keys.append(event.name)
                if event.name in ("pagedown", "ctrl_y"):
                    return SheetStep()
                if event.name == "escape":
                    return SheetStep(done=True, result=None)
            return None

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("hi", agent_name="dev")
    reducer.start_tool_call("search", {"q": "x"}, tool_use_id="t1", agent_name="dev")
    reducer.finish_tool_call("t1", result_text="done")
    reducer.append_prose("answer", agent_name="dev")
    reducer.finalize_prose(agent_name="dev")
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store, reducer=reducer, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        sheet_task = asyncio.create_task(app.run_sheet(_ProbeSheet()))
        await pilot.pause()
        assert app._open_sheet() is not None

        # Click a visible transcript widget (minimal rollup or transcript scroll) to attempt focus steal
        scroll = app.query_one("#transcript-scroll")
        await pilot.click(scroll)
        await pilot.pause()

        await pilot.press("pagedown")
        await pilot.pause()
        await pilot.press("ctrl+y")
        await pilot.pause()

        assert "pagedown" in received_keys
        assert "ctrl_y" in received_keys

        await pilot.press("escape")
        await pilot.pause()
        assert await asyncio.wait_for(sheet_task, timeout=2.0) is None


@pytest.mark.asyncio
async def test_workbench_invalidates_stale_file_completions_on_agent_cwd_switch(
    tmp_path: Path,
) -> None:
    """Blocker #5 + Simplification #8: switching agent cwd invalidates stale menu candidates before Tab."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "prefix-a.txt").write_text("a", encoding="utf-8")
    (dir_b / "prefix-b.txt").write_text("b", encoding="utf-8")

    adapter = CompletionAdapter(
        agents=["a", "b"],
        current_agent="a",
        cwd=dir_a,
        live_extra_commands=LIVE_EXTRA_COMMANDS,
    )
    app = WorkbenchApp(
        store=SessionActivityStore(),
        default_agent="a",
        available_agents=["a", "b"],
        completion_adapter=adapter,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        composer = app.query_one("#live-composer", LiveComposer)

        # Open completions for `prefix-` in dir_a
        composer.set_text("prefix-")
        composer.force_open_completions()
        await pilot.pause()
        assert any("prefix-a.txt" in c.text for c in composer._current_candidates)

        # Switch agent + cwd to dir_b
        app.set_agents(["a", "b"], current_agent="b", cwd=dir_b)
        await pilot.pause()
        assert composer._current_candidates == []

        # Pressing Tab now must insert prefix-b.txt, never stale prefix-a.txt!
        await pilot.press("tab")
        await pilot.pause()
        assert "prefix-b.txt" in composer.text
        assert "prefix-a.txt" not in composer.text


@pytest.mark.asyncio
async def test_stream_alt_backspace_punctuation_and_shift_tab_empty_gate() -> None:
    """Keybinding polish: Alt+Backspace stops at punctuation; Ctrl+W stops at whitespace; Shift+Tab gated on empty."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    tier_cycles = 0

    def _cycle_tier() -> str:
        nonlocal tier_cycles
        tier_cycles += 1
        return f"tier {tier_cycles}"

    input_q: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=lambda _t: asyncio.sleep(0, result=0),
        on_cycle_service_tier=_cycle_tier,
        output_stream=io.StringIO(),
        input_queue=input_q,
        prompt_mark_fn=lambda _c: None,
        cols=80,
        rows=24,
    )
    run_task = asyncio.create_task(session.run())
    try:
        await asyncio.sleep(0.03)
        # Shift+Tab on empty buffer cycles service tier
        await input_q.put(b"\x1b[Z")
        await asyncio.sleep(0.03)
        assert tier_cycles == 1

        # Type tool ref; Shift+Tab with non-empty buffer must NOT cycle service tier
        await input_q.put(b"^tool:list_repo_files")
        await asyncio.sleep(0.03)
        await input_q.put(b"\x1b[Z")
        await asyncio.sleep(0.03)
        assert tier_cycles == 1

        # Alt+Backspace deletes only up to punctuation '_'
        await input_q.put(b"\x1b\x7f")
        await asyncio.sleep(0.03)
        assert session.buffer == "^tool:list_repo_"

        # Ctrl+W deletes the entire whitespace-delimited token
        await input_q.put(b"\x17")
        await asyncio.sleep(0.03)
        assert session.buffer == ""

        await input_q.put(b"\x04")
        await asyncio.wait_for(run_task, timeout=2.0)
    finally:
        if not run_task.done():
            run_task.cancel()
