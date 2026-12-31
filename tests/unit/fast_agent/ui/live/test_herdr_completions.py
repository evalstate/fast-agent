"""Live terminal mentions are text edits; only explicit shortcuts navigate."""

from __future__ import annotations

import asyncio
import io
from unittest.mock import AsyncMock

import pytest

from fast_agent.integrations import herdr_navigation, herdr_terminals
from fast_agent.integrations.herdr_terminals import HerdrTerminal
from fast_agent.ui.live.draft_tokens import format_draft_pill
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.sheet_host import KeyEvent, layout_frame
from fast_agent.ui.live.stream_session import StreamSession
from fast_agent.ui.live.widgets import LiveComposer
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completion_adapter import (
    CompletionAdapter,
    CompletionQuery,
    completion_frame,
)

LOCAL = HerdrTerminal(
    "t27",
    name="review",
    where="fast-agent / checks",
    title="Inspect compiler",
    status="idle",
    parent="t5",
)
REMOTE = HerdrTerminal(
    "build.box/t5",
    agent="fast-agent",
    where="API / checks",
    title="Validate compiler",
    status="working",
)
SERVICE = HerdrTerminal("t2", name="server", service=True, updated_ms=9999)


@pytest.fixture
def terminals(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    monkeypatch.setenv("HC_TERMINAL_ID", "t5")
    monkeypatch.setenv("HC_TERMINAL_SOCKET", "/nonexistent/hc.sock")
    listing = AsyncMock(return_value=(SERVICE, REMOTE, LOCAL))
    monkeypatch.setattr(herdr_terminals, "list_herdr_terminals", listing)
    return listing


@pytest.fixture
def navigate(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    action = AsyncMock(return_value=None)
    monkeypatch.setattr(herdr_navigation, "navigate_herdr_terminal", action)
    return action


@pytest.mark.asyncio
async def test_herdr_mentions_are_lazy_scoped_and_insert_exact_addresses(
    terminals: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = CompletionAdapter()
    for line in ("^", "one^h:foo", "!echo ^h:foo", "/model ^h:foo", "^h:s3://file"):
        assert not any(c.herdr_address for c in adapter.query(CompletionQuery(line))[0])
    assert "^herdr:" in {c.text for c in adapter.query(CompletionQuery("^h"))[0]}
    assert format_draft_pill("^h:re", cursor_offset=5) is None
    assert format_draft_pill("^h:s3://file", cursor_offset=12) is not None
    assert adapter.query(CompletionQuery("^h:"))[0] == []
    terminals.assert_not_called()

    rows, _ = await adapter.refresh(CompletionQuery("^h:"))
    assert [c.herdr_address for c in rows] == ["t27", "build.box/t5", "t2"]
    frame = completion_frame(rows, 1, cols=100)
    assert frame.echo == "build.box/t5"
    display = "\n".join(line.plain for line, _ in layout_frame(frame, 100, 7))
    for detail in ("review", "API / checks", "Validate compiler", "working", "peek", "go to"):
        assert detail in display

    for query in ("^h:build.box/t", "^herdr:VALIDATE", "^h:vldt", "^h:api"):
        before = "Review.\nAsk " + query
        rows, _ = adapter.query(CompletionQuery(before))
        assert len(rows) == 1
        draft, caret = adapter.apply_candidate(before + " next", len(before), rows, None)
        assert draft == "Review.\nAsk build.box/t5 next"
        assert caret == len(draft) - 5
    terminals.assert_awaited_once()
    monkeypatch.delenv("HC_TERMINAL_ID")
    for line in ("^h", "^h:", "^herdr:t2"):
        rows, _ = adapter.query(CompletionQuery(line))
        assert not any(c.herdr_address or c.text == "^herdr:" for c in rows)


@pytest.mark.asyncio
async def test_typing_during_lookup_shares_snapshot_and_caches_unavailability(
    terminals: AsyncMock,
) -> None:
    started = asyncio.Event()
    finish = asyncio.Event()

    async def lookup() -> None:
        started.set()
        await finish.wait()

    terminals.side_effect = lookup
    adapter = CompletionAdapter()
    pending = asyncio.create_task(adapter.refresh(CompletionQuery("^h:")))
    await started.wait()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    finish.set()
    assert await adapter.refresh(CompletionQuery("^h:re")) == ([], "Herdr unavailable")
    assert not adapter.needs_async_warmup("^h:rev")
    terminals.assert_awaited_once()


@pytest.mark.asyncio
async def test_terminal_menu_contrast_in_fullscreen(terminals: AsyncMock) -> None:
    terminals.return_value = (
        LOCAL,
        HerdrTerminal(
            "t9", agent="fast-agent", where="fast-agent / 2", title="Review release", status="idle"
        ),
    )
    app = WorkbenchApp()
    async with app.run_test(size=(100, 26)) as pilot:
        composer = app.query_one(LiveComposer)
        await app.completion_adapter.herdr_mentions.load()
        composer.set_text("^h:")
        await pilot.pause()
        hint = composer.query_one("#composer-hint")
        selected, other = hint.render_line(0), hint.render_line(1)
        # Check the final styles including the foreground inherited from Textual.
        cursor = next(style for text, style, _ in selected if "Inspect compiler" in text)
        assert cursor and cursor.reverse and not cursor.dim
        assert cursor.color is None or cursor.color.is_default
        assert other.text.count("fast-agent") == 1
        for part in ("fast-agent / 2", "Review release", "idle"):
            style = next(style for text, style, _ in other if part in text)
            assert not style or not style.dim


@pytest.mark.asyncio
async def test_workbench_navigation_preserves_draft_and_selection(
    terminals: AsyncMock,
    navigate: AsyncMock,
) -> None:
    app = WorkbenchApp()
    async with app.run_test(size=(110, 30)) as pilot:
        composer = app.query_one(LiveComposer)
        draft = "Ask ^h:checks"
        composer.set_text(draft)
        await pilot.pause(0.2)
        assert composer.has_open_completion_menu()
        await pilot.press("down")
        navigate.assert_not_called()
        await pilot.press("ctrl+p")
        navigate.assert_awaited_once_with(REMOTE.address, peek=True)
        await pilot.press("ctrl+g")
        navigate.assert_awaited_with(REMOTE.address, peek=False)
        assert composer.text == draft and composer.get_caret() == len(draft)
        await pilot.press("tab")
        assert composer.text == "Ask build.box/t5 "
        assert not app.is_turn_active
        assert navigate.await_count == 2


@pytest.mark.asyncio
async def test_scrollback_navigation_preserves_draft_and_selection(
    terminals: AsyncMock,
    navigate: AsyncMock,
) -> None:
    adapter = CompletionAdapter()
    await adapter.herdr_mentions.load()
    session = StreamSession(
        SessionActivityStore(),
        completion_adapter=adapter,
        output_stream=io.StringIO(),
        cols=100,
        rows=24,
        no_color=True,
    )
    draft = "Ask ^herdr:comp"
    session.set_buffer(draft)
    await session.handle_event(KeyEvent("down"))
    for key in ("ctrl_p", "ctrl_g"):
        await session.handle_event(KeyEvent(key))
        await asyncio.sleep(0)
        navigate.assert_awaited_with(REMOTE.address, peek=key == "ctrl_p")
        assert session.buffer == draft
    await session.handle_event(KeyEvent("escape"))
    assert session.buffer == draft and not session._query_completions()[0]
    session.set_buffer("Ask ^h:review")
    await session.handle_event(KeyEvent("left"))
    session._redraw_now()
    # Reading the choices can outlast the cache: still accept the visible row.
    adapter.herdr_mentions._expires = 0
    terminals.return_value = ()
    await session.handle_event(KeyEvent("enter"))
    assert session.buffer == "Ask t27 "
    assert await adapter.refresh(CompletionQuery("^h:")) == ([], "No other live Herdr terminals")
    assert terminals.await_count == 2
    assert navigate.await_count == 2


@pytest.mark.asyncio
async def test_scrollback_cursor_move_and_edit_refresh_expired_herdr_snapshot(
    terminals: AsyncMock,
) -> None:
    adapter = CompletionAdapter()
    output = io.StringIO()
    input_queue: asyncio.Queue[bytes | None] = asyncio.Queue()
    session = StreamSession(
        SessionActivityStore(),
        completion_adapter=adapter,
        input_queue=input_queue,
        output_stream=output,
        cols=100,
        rows=24,
        no_color=True,
    )
    run_task = asyncio.create_task(session.run())
    try:
        for _ in range(20):
            if session._running:
                break
            await asyncio.sleep(0.01)
        assert session._running

        async def wait_for_warmup() -> None:
            task = session._host_services.completion_warmup.task
            assert task is not None, "expected Herdr completion warmup task to be scheduled"
            await task

        # Initial typing warms the snapshot and populates the menu.
        session._input_queue.put_nowait(b"Ask ^h:rev")
        await asyncio.sleep(0.02)
        await wait_for_warmup()
        assert terminals.await_count == 1
        assert [c.herdr_address for c in session._query_completions()[0]] == ["t27"]

        # Expire snapshot, then move left: menu drops to loading hint and lookup is scheduled.
        updated = HerdrTerminal(
            "t99",
            name="review-new",
            where="fast-agent / checks",
            title="Fresh review",
            status="idle",
            parent="t5",
        )
        terminals.return_value = (updated,)
        adapter.herdr_mentions._expires = 0
        session._input_queue.put_nowait(b"\x1b[D")  # left
        await asyncio.sleep(0.02)
        assert session.get_caret() == len("Ask ^h:re")
        assert session._query_completions() == ([], "Looking up Herdr terminals…")
        assert terminals.await_count == 1  # no IO during render
        await wait_for_warmup()
        assert terminals.await_count == 2
        assert [c.herdr_address for c in session._query_completions()[0]] == ["t99"]

        # Expire snapshot again, then move right: fresh lookup runs and updates menu.
        second = HerdrTerminal(
            "t100",
            name="review-again",
            where="fast-agent / checks",
            title="Second refresh",
            status="idle",
            parent="t5",
        )
        terminals.return_value = (second,)
        adapter.herdr_mentions._expires = 0
        session._input_queue.put_nowait(b"\x1b[C")  # right
        await asyncio.sleep(0.02)
        assert session.get_caret() == len("Ask ^h:rev")
        assert session._query_completions() == ([], "Looking up Herdr terminals…")
        await wait_for_warmup()
        assert terminals.await_count == 3
        assert [c.herdr_address for c in session._query_completions()[0]] == ["t100"]

        # Moving left while fresh does not schedule a refresh storm.
        session._input_queue.put_nowait(b"\x1b[D")
        await asyncio.sleep(0.08)
        assert terminals.await_count == 3

        # Forward delete after the caret also changes the cache key and must refresh when expired.
        session.set_buffer("Ask ^h:rev x", caret=len("Ask ^h:rev"))
        adapter.herdr_mentions._expires = 0
        terminals.return_value = (LOCAL,)
        session._input_queue.put_nowait(b"\x1b[3~")  # delete
        await asyncio.sleep(0.02)
        assert session.buffer == "Ask ^h:revx"
        assert session._query_completions() == ([], "Looking up Herdr terminals…")
        await wait_for_warmup()
        assert terminals.await_count == 4
        assert [c.herdr_address for c in session._query_completions()[0]] == ["t27"]

        # Dismissed menu should not trigger lookups on cursor movement.
        session._input_queue.put_nowait(b"\x1b")  # escape
        await asyncio.sleep(0.02)
        adapter.herdr_mentions._expires = 0
        session._input_queue.put_nowait(b"\x1b[D")  # left
        await asyncio.sleep(0.08)
        assert terminals.await_count == 4
    finally:
        session._input_queue.put_nowait(None)
        await run_task


@pytest.mark.asyncio
async def test_workbench_resize_and_caret_refresh_herdr_menu(
    terminals: AsyncMock, navigate: AsyncMock
) -> None:
    app = WorkbenchApp()
    async with app.run_test(size=(110, 30)) as pilot:
        composer = app.query_one(LiveComposer)
        index = app.completion_adapter.herdr_mentions
        await index.load()
        composer.set_text("Ask ^h:review")
        await pilot.pause()
        assert composer.selected_herdr_address() == LOCAL.address
        index._expires = 0
        terminals.return_value = (HerdrTerminal("t99", name="review"),)
        await pilot.resize_terminal(90, 30)
        await pilot.pause(0.2)
        assert composer.selected_herdr_address() == "t99"
        await pilot.press("home")
        assert not composer.has_open_completion_menu()
        await pilot.press("ctrl+p")
        navigate.assert_not_called()
