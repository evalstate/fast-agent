"""Phase 3 end-to-end host parity tests across StreamSession and WorkbenchApp.

Covers:
1. Unified ElicitationInteractiveSheet (zero legacy widgets) — validation, multi_enum, multiline,
   Ctrl+S submit, Ctrl+X disable_server, URL-mode copy and explicit consent, blocking
   sheet stacking over user pickers, and LiveDisplay.show_url_elicitation leak fix.
2. Live OAuthCallbackSheet E2E via `_capture_pasted_oauth_callback` + `use_live_oauth_callback_prompt`.
3. Interactive ToolReviewSheet E2E via `PluginToolCallReviewContext.request_review` + session rules
   + `/plugins review` inspection/clear.
4. PluginKeymap `c-x c-r` chord parity across StreamSession and WorkbenchApp without wiping draft,
   plus `/help` display.
5. Plugin argument completer `cwd` & `owner_loop` contract via `CompletionAdapter.refresh`.
"""

from __future__ import annotations

import asyncio
import io
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from textual import events

from fast_agent.command_actions.models import PluginCommandActionSpec
from fast_agent.human_input.elicitation_handler import format_elicitation_result
from fast_agent.human_input.elicitation_validation import parse_elicitation_field_specs
from fast_agent.human_input.tool_review_prompt import (
    resolve_tool_review_prompter,
    use_tool_review_prompt,
)
from fast_agent.mcp.oauth_client import _capture_pasted_oauth_callback, _OAuthCallbackContext
from fast_agent.mcp.oauth_prompt import use_live_oauth_callback_prompt
from fast_agent.plugins.models import PluginToolCall, PluginToolCallReviewContext
from fast_agent.ui.live import sheets, stream_session
from fast_agent.ui.live.command_io import (
    LiveCommandIO,
    _live_help_markdown,
)
from fast_agent.ui.live.controller import LiveSessionController
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import (
    ElicitationSheetRequest,
    SessionActivityStore,
)
from fast_agent.ui.live.plugin_keymap import build_plugin_keymap
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import (
    ElicitationInteractiveSheet,
    KeyEvent,
    ListItem,
    ListSheet,
    PasteEvent,
    TextEvent,
)
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.stream_session import StreamSession, TerminalInputParser
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completion_adapter import CompletionAdapter, CompletionQuery

if TYPE_CHECKING:
    from pathlib import Path


def _multi_field_request() -> ElicitationSheetRequest:
    schema: dict[str, Any] = {
        "type": "object",
        "required": ["email", "scopes"],
        "properties": {
            "email": {
                "type": "string",
                "title": "Email",
                "format": "email",
                "default": "not-an-email",
            },
            "scopes": {
                "type": "array",
                "title": "Scopes",
                "minItems": 1,
                "items": {
                    "type": "string",
                    "enum": ["read", "write", "admin"],
                },
            },
            "notes": {
                "type": "string",
                "title": "Notes",
                "maxLength": 200,
                "x-multiline": True,
            },
        },
    }
    fields = parse_elicitation_field_specs(schema, default_prompt="Provide credentials")
    assert [f.kind for f in fields] == ["string", "multi_enum", "string"]
    assert fields[0].format == "email"
    assert fields[1].min_items == 1
    assert fields[2].multiline is True
    return ElicitationSheetRequest(
        request_id="req-p3-multi",
        server_name="github",
        agent_name="dev",
        message="Configure access",
        mode="form",
        fields=fields,
        raw_schema=schema,
    )


def _make_stream_controller_and_session(
    *,
    copy_fn: Any = None,
    plugin_keymap: Any = None,
    on_plugin_shortcut: Any = None,
) -> tuple[SessionActivityStore, ActivityReducer, LiveSessionController, StreamSession]:
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    controller = LiveSessionController(
        store=store,
        reducer=reducer,
        current_agent="dev",
        available_agents=["dev"],
    )
    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf, cols=100, rows=30, no_color=True)
    session = StreamSession(
        store,
        reducer=reducer,
        renderer=renderer,
        output_stream=buf,
        copy_fn=copy_fn,
        plugin_keymap=plugin_keymap,
        on_plugin_shortcut=on_plugin_shortcut,
        no_color=True,
    )
    controller.attach_view(session)
    return store, reducer, controller, session


# ---------------------------------------------------------------------------
# 1. Unified Elicitation parity (zero legacy widgets)
# ---------------------------------------------------------------------------


def test_legacy_elicitation_widgets_deleted_and_url_notice_no_leak() -> None:
    """Zero legacy ElicitationSheet or _ElicitationState remain; show_url_elicitation does not leak."""
    assert not hasattr(sheets, "ElicitationSheet")
    assert not hasattr(sheets, "_SheetInput")
    assert not hasattr(stream_session, "_ElicitationState")
    assert not hasattr(StreamSession, "_build_elicitation_lines")
    assert not hasattr(StreamSession, "_handle_elicitation_event")
    assert not hasattr(StreamSession, "_resolve_elicitation")

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store=store, reducer=reducer)
    display.show_url_elicitation(
        message="Authorize",
        url="https://example.com/auth",
        server_name="github",
    )
    assert store.active_elicitation is None
    assert store.world.phase == "idle"
    assert any(
        "github" in n.message
        and "Authorize" in n.message
        and "https://example.com/auth" in n.message
        and "see prompt" not in n.message
        for n in store.pre_turn_notices
    )


@pytest.mark.asyncio
async def test_unified_elicitation_parity_stream_and_workbench(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-field validation, Ctrl+S submit, Ctrl+X disable_server, and URL copy and consent in both hosts."""
    monkeypatch.setattr("webbrowser.open", lambda *_a, **_kw: pytest.fail("host browser launch"))
    # --- A. StreamSession ---
    copied_stream: list[str] = []
    store_s, _red_s, _ctrl_s, session = _make_stream_controller_and_session(
        copy_fn=lambda t: copied_stream.append(t) or True,
    )

    req_s = _multi_field_request()
    task_s = asyncio.create_task(session.request_elicitation(req_s))
    await asyncio.sleep(0)
    assert store_s.active_elicitation is req_s
    assert session._active_sheet is not None
    assert isinstance(session._active_sheet.sheet, ElicitationInteractiveSheet)

    # Ctrl+S with invalid email ("not-an-email") -> inline error, sheet stays open
    parser = TerminalInputParser()
    for ev in parser.feed(b""):  # Ctrl+S
        await session.handle_event(ev)
    assert not task_s.done()
    assert session._active_sheet.sheet._errors.get("email")

    # Fix email: Ctrl+U clears, type valid email, Tab to scopes, Space selects "read", Ctrl+S submits
    await session.handle_event(KeyEvent("ctrl_u"))
    for ch in "dev@example.com":
        await session.handle_event(TextEvent(ch))
    await session.handle_event(KeyEvent("tab"))
    await session.handle_event(TextEvent(" "))
    for ev in parser.feed(b""):  # Ctrl+S
        await session.handle_event(ev)

    payload_s = await asyncio.wait_for(task_s, timeout=2.0)
    assert payload_s.action == "accept"
    assert payload_s.data == {"email": "dev@example.com", "scopes": ["read"]}
    assert store_s.active_elicitation is None

    # Two-step Ctrl+X resolves disable_server -> "__DISABLE_SERVER__"
    task_dis_s = asyncio.create_task(session.request_elicitation(_multi_field_request()))
    await asyncio.sleep(0)
    for ev in parser.feed(b""):  # Ctrl+X twice (confirm)
        await session.handle_event(ev)
    dis_s = await asyncio.wait_for(task_dis_s, timeout=2.0)
    assert dis_s.action == "disable_server"
    assert format_elicitation_result(dis_s, has_schema=True) == "__DISABLE_SERVER__"

    # Blocking sheet stacks over an open user picker without destroying it
    picker_task = asyncio.create_task(
        session.run_sheet(
            ListSheet(title="Picker", items=[ListItem(key="a", label="Alpha", value="alpha")]),
            kind="user",
        )
    )
    await asyncio.sleep(0)
    url_req = ElicitationSheetRequest(
        request_id="req-url-s",
        server_name="github",
        agent_name="dev",
        message="Open link",
        mode="url",
        url="https://github.com/login/device",
    )
    url_task_s = asyncio.create_task(session.request_elicitation(url_req))
    await asyncio.sleep(0)
    lines = session._build_active_sheet_lines()
    assert lines and any(f";{url_req.url}\x1b\\" in line for line, _ in lines)
    await session.handle_event(KeyEvent("ctrl_o"))
    await session.handle_event(KeyEvent("ctrl_y"))
    await session.handle_event(KeyEvent("enter"))
    assert not url_task_s.done()
    await session.handle_event(KeyEvent("enter"))
    url_res_s = await asyncio.wait_for(url_task_s, timeout=2.0)
    assert url_res_s.action == "accept"
    assert copied_stream == ["https://github.com/login/device"]
    # Picker underneath is still alive!
    assert not picker_task.done()
    await session.handle_event(KeyEvent("enter"))
    assert await asyncio.wait_for(picker_task, timeout=2.0) == "alpha"

    # --- B. WorkbenchApp Pilot ---
    copied_wb: list[str] = []
    store_wb = SessionActivityStore()
    app = WorkbenchApp(
        store=store_wb,
        default_agent="dev",
        allow_mode_switch=True,
        copy_fn=lambda t: copied_wb.append(t) or True,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        req_wb = _multi_field_request()
        task_wb = asyncio.create_task(app.request_elicitation(req_wb))
        await pilot.pause(0.05)
        widget = app.query_one(sheets.WorkbenchSheetWidget)
        assert isinstance(widget.host.sheet, ElicitationInteractiveSheet)

        # Ctrl+S with invalid email -> stays open with inline error
        await pilot.press("ctrl+s")
        await pilot.pause(0.05)
        assert not task_wb.done()
        assert widget.host.sheet._errors.get("email")

        # Fix email, Tab to multi_enum, Space to select "read", Ctrl+S to submit
        await pilot.press("ctrl+u")
        for ch in "dev@example.com":
            await pilot.press(ch)
        await pilot.press("tab")
        await pilot.press("space")
        await pilot.press("ctrl+s")
        payload_wb = await asyncio.wait_for(task_wb, timeout=2.0)
        assert payload_wb.action == "accept"
        assert payload_wb.data == {"email": "dev@example.com", "scopes": ["read"]}
        assert store_wb.active_elicitation is None

        # Two-step Ctrl+X resolves disable_server
        task_dis_wb = asyncio.create_task(app.request_elicitation(_multi_field_request()))
        await pilot.pause(0.05)
        await pilot.press("ctrl+x")
        await pilot.pause(0.02)
        await pilot.press("ctrl+x")
        dis_wb = await asyncio.wait_for(task_dis_wb, timeout=2.0)
        assert dis_wb.action == "disable_server"

        # The former open shortcut must not dismiss the prompt or switch modes.
        url_task_wb = asyncio.create_task(app.request_elicitation(url_req))
        await pilot.pause(0.05)
        await pilot.press("ctrl+o")
        await pilot.pause(0.05)
        await pilot.press("ctrl+y")
        await pilot.pause(0.05)
        assert app.return_value is None
        assert copied_wb == ["https://github.com/login/device"]
        await pilot.press("enter")
        assert not url_task_wb.done()
        await pilot.press("enter")
        url_res_wb = await asyncio.wait_for(url_task_wb, timeout=2.0)
        assert url_res_wb.action == "accept"


# ---------------------------------------------------------------------------
# 2. OAuth paste-callback E2E
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_oauth_paste_callback_e2e_stream_and_workbench() -> None:
    """_capture_pasted_oauth_callback opens OAuthCallbackSheet, rejects bad URL, accepts valid callback."""
    ctx = _OAuthCallbackContext(
        event_handler=None,
        server_name="hf-mcp",
        emit_console_output=False,
        abort_event=None,
        selected_redirect_port=8765,
        redirect_path="/callback",
        allow_paste_fallback=True,
        authorization_url="https://auth.example.com/authorize?client_id=123",
    )

    # --- StreamSession ---
    _store_s, _red_s, ctrl_s, session = _make_stream_controller_and_session()
    with use_live_oauth_callback_prompt(
        ctrl_s.handle_oauth_callback_prompt, push_process_global=True
    ):
        oauth_task_s = asyncio.create_task(_capture_pasted_oauth_callback(ctx))
        await asyncio.sleep(0.02)
        assert session._active_sheet is not None

        # Invalid URL paste -> rejected, sheet stays open
        await session.handle_event(PasteEvent("https://example.com/no-code"))
        await session.handle_event(KeyEvent("enter"))
        assert not oauth_task_s.done()

        # Clear and paste valid callback URL
        await session.handle_event(KeyEvent("ctrl_u"))
        await session.handle_event(
            PasteEvent("http://localhost:8765/callback?code=abc123&state=xyz789")
        )
        await session.handle_event(KeyEvent("enter"))
        result_s = await asyncio.wait_for(oauth_task_s, timeout=2.0)
        assert result_s == "http://127.0.0.1:8765/callback?code=abc123&state=xyz789"

    # --- WorkbenchApp Pilot ---
    store_wb = SessionActivityStore()
    app = WorkbenchApp(store=store_wb, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        with use_live_oauth_callback_prompt(
            app.controller.handle_oauth_callback_prompt, push_process_global=True
        ):
            oauth_task_wb = asyncio.create_task(_capture_pasted_oauth_callback(ctx))
            await pilot.pause(0.05)
            widget = app.query_one(sheets.WorkbenchSheetWidget)

            # Invalid URL -> rejected, stays open
            widget.post_message(events.Paste("https://example.com/no-code"))
            await pilot.pause(0.05)
            await pilot.press("enter")
            await pilot.pause(0.05)
            assert not oauth_task_wb.done()

            # Valid callback URL -> accepted
            await pilot.press("ctrl+u")
            widget.post_message(
                events.Paste("http://localhost:8765/callback?code=wb-code&state=wb-state")
            )
            await pilot.pause(0.05)
            await pilot.press("enter")
            result_wb = await asyncio.wait_for(oauth_task_wb, timeout=2.0)
            assert result_wb == "http://127.0.0.1:8765/callback?code=wb-code&state=wb-state"


# ---------------------------------------------------------------------------
# 3. Interactive ToolReviewSheet E2E + session rules + /plugins review
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tool_review_sheet_e2e_stream_and_workbench() -> None:
    """ctx.request_review opens ToolReviewSheet; `a` auto-approves subsequent matching call; `r` denies with note."""
    call_1 = PluginToolCall(id="call-1", name="bash", arguments={"command": "pytest -q"})
    call_2 = PluginToolCall(id="call-2", name="bash", arguments={"command": "pytest -q"})
    call_3 = PluginToolCall(id="call-3", name="rm_file", arguments={"path": "important.txt"})

    def _review_ctx(
        calls: tuple[PluginToolCall, ...], prompter: Any
    ) -> PluginToolCallReviewContext:
        return PluginToolCallReviewContext(
            plugin_name="safety-guard",
            agent_name="dev",
            model=None,
            instruction="",
            tools=(),
            history=(),
            request=cast("Any", None),
            config={},
            tool_calls=calls,
            prompter=prompter,
        )

    # --- StreamSession ---
    store_s, red_s, ctrl_s, session = _make_stream_controller_and_session()
    with use_tool_review_prompt(ctrl_s.handle_tool_review, push_process_global=True):
        prompter = resolve_tool_review_prompter()
        assert prompter is not None

        # 1) Press 'a' to approve + add session rule
        ctx1 = _review_ctx((call_1,), prompter)
        t1 = asyncio.create_task(ctx1.request_review())
        await asyncio.sleep(0.02)
        assert session._active_sheet is not None
        await session.handle_event(TextEvent("a"))
        out1 = await asyncio.wait_for(t1, timeout=2.0)
        assert out1.available is True
        assert out1.decisions["call-1"].verdict == "approve_session"
        assert out1.denials() == {}

        # 2) Second matching call auto-approves WITHOUT opening a sheet!
        ctx2 = _review_ctx((call_2,), prompter)
        out2 = await asyncio.wait_for(ctx2.request_review(), timeout=2.0)
        assert out2.decisions["call-2"].verdict == "approve_session"
        assert out2.decisions["call-2"].auto is True
        assert session._active_sheet is None

        # 3) `/plugins review` lists rule, `/plugins review clear` removes it
        cmd_io = LiveCommandIO(
            live_mode="scrollback", store=store_s, reducer=red_s, agent_name="dev"
        )
        await ctrl_s.dispatch_slash("/plugins review", command_io=cmd_io)
        assert ctrl_s.review_rules.list_rules()
        await ctrl_s.dispatch_slash("/plugins review clear", command_io=cmd_io)
        assert not ctrl_s.review_rules.list_rules()

        # 4) Press 'r' + note + Enter -> deny_with_note
        ctx3 = _review_ctx((call_3,), prompter)
        t3 = asyncio.create_task(ctx3.request_review())
        await asyncio.sleep(0.02)
        await session.handle_event(TextEvent("r"))
        for ch in "do not delete":
            await session.handle_event(TextEvent(ch))
        await session.handle_event(KeyEvent("enter"))
        out3 = await asyncio.wait_for(t3, timeout=2.0)
        assert out3.denials() == {"call-3": "Denied by user: do not delete"}

    # --- WorkbenchApp Pilot ---
    store_wb = SessionActivityStore()
    app = WorkbenchApp(store=store_wb, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        with use_tool_review_prompt(app.controller.handle_tool_review, push_process_global=True):
            prompter_wb = resolve_tool_review_prompter()
            assert prompter_wb is not None

            # 'a' approves + records session rule
            ctx_wb1 = _review_ctx((call_1,), prompter_wb)
            t_wb1 = asyncio.create_task(ctx_wb1.request_review())
            await pilot.pause(0.05)
            assert app._open_sheet() is not None
            await pilot.press("a")
            out_wb1 = await asyncio.wait_for(t_wb1, timeout=2.0)
            assert out_wb1.decisions["call-1"].verdict == "approve_session"

            # Second matching call auto-approves without opening a sheet
            ctx_wb2 = _review_ctx((call_2,), prompter_wb)
            out_wb2 = await asyncio.wait_for(ctx_wb2.request_review(), timeout=2.0)
            assert out_wb2.decisions["call-2"].auto is True
            assert app._open_sheet() is None

            # 'r' + note + Enter -> deny_with_note
            ctx_wb3 = _review_ctx((call_3,), prompter_wb)
            t_wb3 = asyncio.create_task(ctx_wb3.request_review())
            await pilot.pause(0.05)
            await pilot.press("r")
            for ch in "unsafe delete":
                await pilot.press(ch)
            await pilot.press("enter")
            out_wb3 = await asyncio.wait_for(t_wb3, timeout=2.0)
            assert out_wb3.denials() == {"call-3": "Denied by user: unsafe delete"}


# ---------------------------------------------------------------------------
# 4. PluginKeymap chord parity (non-destructive to composer draft)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plugin_keymap_chord_parity_preserves_draft() -> None:
    """`c-x c-r` triggers `/review-pr` in Stream and Workbench without wiping the user's draft."""
    keymap = build_plugin_keymap(
        {
            "review-pr": PluginCommandActionSpec(
                name="review-pr",
                handler="fake:review_pr",
                description="Review current PR",
                key="c-x c-r",
            )
        }
    )
    assert len(keymap.bindings) == 1
    assert "`ctrl+x ctrl+r` `/review-pr`" in _live_help_markdown("scrollback", plugin_keymap=keymap)
    assert "`ctrl+x ctrl+r` `/review-pr`" in _live_help_markdown("fullscreen", plugin_keymap=keymap)

    # --- StreamSession ---
    triggered_stream: list[str] = []

    async def _on_stream_shortcut(binding: Any) -> None:
        triggered_stream.append(binding.command)

    _store_s, _red_s, _ctrl_s, session = _make_stream_controller_and_session(
        plugin_keymap=keymap,
        on_plugin_shortcut=_on_stream_shortcut,
    )
    session.set_buffer("keep my draft intact")
    parser = TerminalInputParser()
    for ev in parser.feed(b""):  # Ctrl+X then Ctrl+R
        await session.handle_event(ev)

    assert triggered_stream == ["/review-pr"]
    assert session.buffer == "keep my draft intact"

    # --- WorkbenchApp Pilot ---
    triggered_wb: list[str] = []

    async def _on_wb_shortcut(binding: Any) -> None:
        triggered_wb.append(binding.command)

    store_wb = SessionActivityStore()
    app = WorkbenchApp(
        store=store_wb,
        default_agent="dev",
        initial_draft="keep wb draft intact",
        plugin_keymap=keymap,
        on_plugin_shortcut=_on_wb_shortcut,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+x")
        await pilot.pause(0.05)
        await pilot.press("ctrl+r")
        await pilot.pause(0.05)
        assert triggered_wb == ["/review-pr"]
        assert app.get_buffer() == "keep wb draft intact"


# ---------------------------------------------------------------------------
# 5. Plugin completer `cwd` & `owner_loop` contract
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_plugin_completer_receives_cwd_and_runs_on_owner_loop(tmp_path: Path) -> None:
    """Async plugin completer via CompletionAdapter.refresh gets ctx.session_cwd == tmp_path on owner_loop."""
    owner_loop = asyncio.get_running_loop()
    observed: dict[str, Any] = {}

    async def _fake_completer(ctx: Any) -> list[str]:
        observed["loop"] = asyncio.get_running_loop()
        observed["cwd"] = ctx.session_cwd
        observed["current_token"] = ctx.current_token
        return ["bar-one", "bar-two"]

    spec = PluginCommandActionSpec(
        name="foo",
        handler="fake:foo",
        description="Foo plugin command",
        completer="fake:completer",
    )

    class _FakeAgent:
        name = "dev"
        config = SimpleNamespace(source_path=tmp_path / "agent.yaml")

    class _FakeProvider:
        def __init__(self) -> None:
            self.plugin_commands = {"foo": spec}
            self.plugin_command_base_path = tmp_path

        def _agent(self, _name: str) -> Any:
            return _FakeAgent()

        def registered_agents(self) -> dict[str, Any]:
            return {"dev": _FakeAgent()}

    adapter = CompletionAdapter(
        agents=["dev"],
        current_agent="dev",
        agent_provider=_FakeProvider(),
        cwd=tmp_path,
        owner_loop=owner_loop,
    )
    # Bypass dynamic module import and inject our async completer directly
    cast("Any", adapter._completer)._get_plugin_command_completer = lambda _spec, _base: (
        _fake_completer
    )

    assert adapter.needs_async_warmup("/foo ba") is True
    cands, _err = await adapter.refresh(
        CompletionQuery(text_before_cursor="/foo ba", requested=True, inserted=False)
    )
    assert observed["loop"] is owner_loop
    assert observed["cwd"] == tmp_path
    assert any("bar-one" in c.display or "bar-one" in c.text for c in cands)


# ---------------------------------------------------------------------------
# 6. Phase 3 review regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sheet_cancelled_during_mount_does_not_steal_focus() -> None:
    from fast_agent.ui.live.sheet_host import TextSheet

    app = WorkbenchApp()
    async with app.run_test() as pilot:
        task = asyncio.create_task(app.run_sheet(TextSheet("Name")))
        await asyncio.sleep(0)  # Registered in the DOM, but still awaiting Mount.
        assert not app.query_one(sheets.WorkbenchSheetWidget).is_mounted
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await pilot.pause()
        assert not app.query(sheets.WorkbenchSheetWidget)
        assert app.query_one("#live-composer").has_focus_within


@pytest.mark.asyncio
async def test_workbench_sheet_stacking_no_duplicate_ids_and_buried_cancel() -> None:
    """Workbench stacks user -> blocking -> blocking, buries late user picker, and restores cleanly."""
    from fast_agent.ui.live.sheet_host import TextSheet

    store = SessionActivityStore()
    app = WorkbenchApp(store=store, default_agent="dev")
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        user_task = asyncio.create_task(app.run_sheet(TextSheet("User picker"), kind="user"))
        await pilot.pause(0.05)
        assert len(app.query(sheets.WorkbenchSheetWidget)) == 1

        block1_task = asyncio.create_task(app.run_sheet(TextSheet("Blocking 1"), kind="blocking"))
        await pilot.pause(0.05)
        assert len(app.query(sheets.WorkbenchSheetWidget)) == 2
        top = app._open_sheet()
        assert top is not None
        assert top.host.sheet.frame().title == "Blocking 1"

        block2_task = asyncio.create_task(app.run_sheet(TextSheet("Blocking 2"), kind="blocking"))
        await pilot.pause(0.05)
        assert len(app.query(sheets.WorkbenchSheetWidget)) == 3
        top = app._open_sheet()
        assert top is not None
        assert top.host.sheet.frame().title == "Blocking 2"

        # Cancel the buried first blocking sheet while Blocking 2 is on top
        block1_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await block1_task
        await pilot.pause(0.05)

        # Blocking 2 must remain visible and on top
        top = app._open_sheet()
        assert top is not None
        assert top.host.sheet.frame().title == "Blocking 2"
        assert top.display is True

        # A delayed user picker arriving while Blocking 2 is active must mount buried below it
        late_user_task = asyncio.create_task(
            app.run_sheet(TextSheet("Late user picker"), kind="user")
        )
        await pilot.pause(0.05)
        assert user_task.done()
        top = app._open_sheet()
        assert top is not None
        assert top.host.sheet.frame().title == "Blocking 2"
        assert top.display is True

        # Dismiss Blocking 2 -> Late user picker becomes visible
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert await block2_task is None
        top = app._open_sheet()
        assert top is not None
        assert top.host.sheet.frame().title == "Late user picker"
        assert top.display is True

        # Dismiss Late user picker -> composer is restored and visible
        await pilot.press("escape")
        await pilot.pause(0.05)
        assert await late_user_task is None
        assert app._open_sheet() is None
        assert len(app.query(sheets.WorkbenchSheetWidget)) == 0
        assert app.query_one("#live-composer").display is True


@pytest.mark.asyncio
async def test_stream_execute_turn_plugins_review_clear_revokes_rule_and_headless_denies() -> None:
    """`/plugins review clear` via `execute_turn` revokes session rules; headless review fails closed."""
    store, reducer, controller, session = _make_stream_controller_and_session()
    cmd_io = LiveCommandIO(live_mode="scrollback", store=store, reducer=reducer)

    from fast_agent.human_input.tool_review_prompt import resolve_tool_review_prompter
    from fast_agent.types import PromptMessageExtended

    dummy_msg = PromptMessageExtended(role="assistant", content=[])

    # First review: press 'a' to approve_session
    with use_tool_review_prompt(controller.handle_tool_review, push_process_global=True):
        review_ctx = PluginToolCallReviewContext(
            plugin_name="safety",
            agent_name="dev",
            model="sonnet",
            instruction="test",
            tools=(),
            history=(),
            request=dummy_msg,
            tool_calls=(PluginToolCall(id="c1", name="edit_file", arguments={"path": "src/a.py"}),),
            config={},
            prompter=resolve_tool_review_prompter(),
        )
        task1 = asyncio.create_task(review_ctx.request_review())
        await asyncio.sleep(0)
        assert session._active_sheet is not None
        await session.handle_event(TextEvent("a"))
        out1 = await task1
        assert out1.decisions["c1"].verdict == "approve_session"
        assert controller.review_rules.list_rules()

        # Clear via execute_turn (the exact path Stream idle submissions use!)
        exit_code = await controller.execute_turn(
            "/plugins review clear",
            command_io=cmd_io,
        )
        assert exit_code == 0
        assert not controller.review_rules.list_rules()

        # Next review must prompt again instead of auto-approving
        review_ctx2 = PluginToolCallReviewContext(
            plugin_name="safety",
            agent_name="dev",
            model="sonnet",
            instruction="test",
            tools=(),
            history=(),
            request=dummy_msg,
            tool_calls=(PluginToolCall(id="c2", name="edit_file", arguments={"path": "src/a.py"}),),
            config={},
            prompter=resolve_tool_review_prompter(),
        )
        task2 = asyncio.create_task(review_ctx2.request_review())
        await asyncio.sleep(0)
        assert session._active_sheet is not None
        await session.handle_event(KeyEvent("escape"))
        out2 = await task2
        assert out2.decisions["c2"].verdict == "deny"

    # Headless (no view) must return explicit denials for every call so denials() fails closed
    controller.attach_view(None)
    from fast_agent.human_input.tool_review_prompt import ToolReviewItem, ToolReviewRequest

    headless_req = ToolReviewRequest(
        plugin_name="safety",
        agent_name="dev",
        items=(
            ToolReviewItem(
                call=PluginToolCall(id="h1", name="shell", arguments={"cmd": "rm -rf /"})
            ),
        ),
    )
    headless_out = await controller.handle_tool_review(headless_req)
    assert headless_out.available is False
    assert "h1" in headless_out.denials()
    assert headless_out.decisions["h1"].verdict == "deny"


@pytest.mark.asyncio
async def test_real_sdk_url_elicitation_handler_routes_to_live_sheet() -> None:
    """Real SDK `make_forms_elicitation_handler` + `ElicitRequestURLParams` opens URL consent sheet."""
    from mcp_types import ElicitRequestURLParams, ElicitResult

    from fast_agent.human_input.elicitation_handler import use_live_elicitation_prompt
    from fast_agent.human_input.elicitation_state import elicitation_state
    from fast_agent.mcp.elicitation_handlers import make_forms_elicitation_handler

    _store, _reducer, controller, session = _make_stream_controller_and_session()
    server_name = "test-url-mcp-server"
    elicitation_state.disabled_servers.discard(server_name)
    handler = make_forms_elicitation_handler(
        agent_name="dev",
        server_name=server_name,
    )
    params = ElicitRequestURLParams(
        mode="url",
        message="Authorize GitHub access",
        url="https://github.com/login/oauth/authorize?client_id=abc",
        elicitation_id="elicit-url-1",
    )

    with use_live_elicitation_prompt(controller.handle_elicitation):
        # 1. Decline via Esc
        t1 = asyncio.create_task(handler(cast("Any", None), params))
        await asyncio.sleep(0)
        assert session._active_sheet is not None
        assert isinstance(session._active_sheet.sheet, ElicitationInteractiveSheet)
        assert session._active_sheet.sheet.request.mode == "url"
        await session.handle_event(KeyEvent("escape"))
        res1 = await t1
        assert isinstance(res1, ElicitResult)
        assert res1.action in ("cancel", "decline")

        # 2. Review then accept without opening or copying the URL.
        t2 = asyncio.create_task(handler(cast("Any", None), params))
        await asyncio.sleep(0)
        assert session._active_sheet is not None
        await session.handle_event(KeyEvent("enter"))
        assert session._active_sheet is not None
        assert not t2.done()
        await session.handle_event(KeyEvent("enter"))
        res2 = await t2
        assert isinstance(res2, ElicitResult)
        assert res2.action == "accept"

        # 3. Disable server via Ctrl+X (two-press confirm if armed, or single press)
        t3 = asyncio.create_task(handler(cast("Any", None), params))
        await asyncio.sleep(0)
        assert session._active_sheet is not None
        await session.handle_event(KeyEvent("ctrl_x"))
        if not t3.done():
            await session.handle_event(KeyEvent("ctrl_x"))
        res3 = await t3
        assert isinstance(res3, ElicitResult)
        assert res3.action == "cancel"
        assert elicitation_state.is_disabled(server_name)
    elicitation_state.disabled_servers.discard(server_name)


@pytest.mark.asyncio
async def test_cancel_sheet_editor_terminates_child_before_host_resumes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cancelling `edit_text_externally` kills & reaps the slow $EDITOR child before restoring host."""
    import os
    import sys

    pid_file = tmp_path / "editor.pid"
    script = tmp_path / "slow_editor.py"
    script.write_text(
        "import os, pathlib, sys, time\n"
        f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("VISUAL", f"{sys.executable} {script}")
    monkeypatch.delenv("EDITOR", raising=False)

    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False

    # --- A. StreamSession ---
    _store, _reducer, _ctrl, session = _make_stream_controller_and_session()
    session._running = True
    session._stopping = False
    events_log: list[str] = []
    monkeypatch.setattr(session, "_resolve_tty_fd", lambda: 0)
    monkeypatch.setattr(
        session, "_leave_raw_mode", lambda _loop, **_kwargs: events_log.append("leave")
    )

    def _enter_raw(_loop: Any) -> None:
        pid = int(pid_file.read_text().strip())
        assert not _pid_alive(pid), "Editor child must be dead BEFORE Stream restores raw mode!"
        events_log.append("enter")

    monkeypatch.setattr(session, "_enter_raw_mode", _enter_raw)

    task = asyncio.create_task(session.edit_text_externally("hello", cursor=5))
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        await asyncio.sleep(0.02)
    assert pid_file.exists(), "Slow editor subprocess did not start"
    child_pid = int(pid_file.read_text().strip())
    assert _pid_alive(child_pid)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not _pid_alive(child_pid)
    assert events_log == ["leave", "enter"]

    # --- B. Stopped StreamSession must NOT re-enter raw mode ---
    pid_file.unlink()
    events_log.clear()
    session._stopping = True
    task2 = asyncio.create_task(session.edit_text_externally("hello", cursor=5))
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        await asyncio.sleep(0.02)
    task2.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task2
    assert events_log == ["leave"]

    # --- C. WorkbenchApp suspend() ---
    from contextlib import contextmanager

    pid_file.unlink()
    wb_events: list[str] = []
    store_wb = SessionActivityStore()
    app = WorkbenchApp(store=store_wb, default_agent="dev")
    monkeypatch.setattr(type(app), "is_headless", property(lambda _self: False))
    monkeypatch.setattr(app, "_driver", SimpleNamespace(can_suspend=True, _hung_up=False))
    monkeypatch.setattr(app, "_exit_tty_control_writer", lambda: wb_events.append("exit_tty"))
    monkeypatch.setattr(app, "_enter_tty_control_writer", lambda: wb_events.append("enter_tty"))

    @contextmanager
    def _fake_suspend():
        wb_events.append("suspend_enter")
        try:
            yield
        finally:
            pid = int(pid_file.read_text().strip())
            assert not _pid_alive(pid), (
                "Editor child must be dead BEFORE Workbench exits suspend()!"
            )
            wb_events.append("suspend_exit")

    monkeypatch.setattr(app, "suspend", _fake_suspend)
    wb_task = asyncio.create_task(app.edit_text_externally("hello wb", cursor=8))
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text().strip():
            break
        await asyncio.sleep(0.02)
    assert pid_file.exists()
    wb_pid = int(pid_file.read_text().strip())
    assert _pid_alive(wb_pid)

    wb_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await wb_task
    assert not _pid_alive(wb_pid)
    assert wb_events == ["exit_tty", "suspend_enter", "suspend_exit"]


@pytest.mark.asyncio
async def test_stream_idle_plugin_chord_opens_blocking_sheet_without_deadlock() -> None:
    """Idle plugin chord in Stream dispatches as background task so blocking sheet receives keys."""
    from fast_agent.ui.live.sheet_host import TextSheet

    keymap = build_plugin_keymap(
        {
            "ask": PluginCommandActionSpec(
                name="ask",
                handler="fake:ask",
                description="Ask via blocking sheet",
                key="c-x c-r",
            )
        }
    )
    sheet_result: list[str | None] = []
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    buf = io.StringIO()
    renderer = PrimaryStreamRenderer(buf, cols=100, rows=30, no_color=True)

    async def _submit_turn(cmd: Any) -> int:
        assert cmd == "/ask"
        ans = await session.run_sheet(TextSheet("Plugin prompt"), kind="blocking")
        sheet_result.append(ans)
        return 0

    async def _immediate_slash(_cmd: str) -> None:
        raise AssertionError(
            "Idle plugin chord must not block handle_event via immediate_slash_handler"
        )

    session = StreamSession(
        store,
        reducer=reducer,
        submit_turn=_submit_turn,
        immediate_slash_handler=_immediate_slash,
        renderer=renderer,
        output_stream=buf,
        plugin_keymap=keymap,
        no_color=True,
    )
    # Trigger chord while idle: handle_event must NOT deadlock!
    await asyncio.wait_for(session.handle_event(KeyEvent("ctrl_x")), timeout=1.0)
    await asyncio.wait_for(session.handle_event(KeyEvent("ctrl_r")), timeout=1.0)
    await asyncio.sleep(0.02)
    assert session._active_sheet is not None

    # Deliver keys to the blocking sheet via handle_event
    for ch in "ok":
        await session.handle_event(TextEvent(ch))
    await session.handle_event(KeyEvent("enter"))
    assert session._active_turn_task is not None
    await asyncio.wait_for(session._active_turn_task, timeout=2.0)
    assert sheet_result == ["ok"]

    # Built-in ^X prefix swallows unknown second key instead of replaying into composer
    session.set_buffer("")
    await session.handle_event(KeyEvent("ctrl_x"))
    await session.handle_event(TextEvent("A"))
    assert session.buffer == ""

    # Built-in ^X prefix swallows unknown second key in WorkbenchApp as well
    store_wb = SessionActivityStore()
    app = WorkbenchApp(store=store_wb, default_agent="dev", plugin_keymap=keymap)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        await pilot.press("ctrl+x")
        await pilot.pause(0.02)
        await pilot.press("A")
        await pilot.pause(0.05)
        assert app.get_buffer() == ""


@pytest.mark.asyncio
async def test_composer_type_ahead_guard_protects_blocking_sheet() -> None:
    """Active composer typing arms a 400ms guard on blocking sheets; idle blocking sheets are instant."""
    from fast_agent.ui.live.sheet_host import TextSheet

    # 1. Idle blocking sheet accepts keys immediately (0ms delay)
    _store, _reducer, _ctrl, session = _make_stream_controller_and_session()
    t_idle = asyncio.create_task(session.run_sheet(TextSheet("Idle blocker"), kind="blocking"))
    await asyncio.sleep(0)
    assert session._active_sheet is not None
    await session.handle_event(TextEvent("a"))
    await session.handle_event(KeyEvent("enter"))
    assert await t_idle == "a"

    # 2. Recent composer keystroke (<450ms) drops TextEvent("a") during 400ms arming window
    await session.handle_event(TextEvent("x"))
    assert session.buffer == "x"
    t_typed = asyncio.create_task(
        session.run_sheet(TextSheet("Type-ahead blocker"), kind="blocking")
    )
    await asyncio.sleep(0)
    assert session._active_sheet is not None
    # Immediately send "a" -> must be dropped by arm_delay_s
    await session.handle_event(TextEvent("a"))
    assert not t_typed.done()
    assert session._active_sheet.sheet.frame().input_value == ("", 0)
    # Wait past 400ms arming window -> keys accepted
    await asyncio.sleep(0.45)
    await session.handle_event(TextEvent("b"))
    await session.handle_event(KeyEvent("enter"))
    assert await t_typed == "b"
