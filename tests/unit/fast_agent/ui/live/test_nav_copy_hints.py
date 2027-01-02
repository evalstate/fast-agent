"""NAV describes the actions on the focused card, even when focus stays put."""

import pytest

from fast_agent.ui.live.model import (
    AssistantProseItem,
    FileEditPreview,
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    ToolRowItem,
    TurnRecord,
)
from fast_agent.ui.live.widgets import (
    AssistantProseWidget,
    ChromeStatic,
    MinimalRollupWidget,
    PayloadStatic,
    SandboxCellWidget,
    SandboxChildWidget,
    SandboxStdoutWidget,
    ToolRowWidget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp


def _app(*items: SandboxCellItem | ToolRowItem | AssistantProseItem) -> WorkbenchApp:
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t", turn_number=1, items=list(items))]
    app = WorkbenchApp(store=store)
    app.disclosure = "detail"
    return app


def _bar(app: WorkbenchApp) -> str:
    # Read the mounted keybar, not a newly rendered copy that could mask stale hints.
    text = str(app.query_one("#keybar", ChromeStatic).render())
    assert text.startswith("NAV") and len(text) <= app.size.width
    return text


@pytest.mark.asyncio
@pytest.mark.parametrize("term", ["xterm-256color", "dumb"])
async def test_sandbox_local_commands_survive_resize(
    monkeypatch: pytest.MonkeyPatch, term: str
) -> None:
    monkeypatch.setenv("TERM", term)
    enter = "enter" if term == "dumb" else "⏎"
    app = _app(
        SandboxCellItem(
            item_id="cell",
            turn_id="t",
            cell_number=1,
            state="completed",
            code="print(x)",
            stdout_text="printed\n" * 50,
            return_text="returned\n" * 50,
        )
    )
    async with app.run_test(size=(104, 32)) as pilot:
        cell = app.query_one(SandboxCellWidget)
        cell.focus()
        await pilot.pause()
        assert not app._sticky_bottom
        assert "copy:" in _bar(app) and "esc back" in _bar(app)
        for cols in (104, 80, 53):
            await pilot.resize_terminal(cols, 32)
            await pilot.wait_for_scheduled_animations()
            bar = _bar(app)
            assert f"{enter} expand" in bar and "s expand" in bar
            assert "c code" in bar and "o stdout" in bar and "r result" in bar
            assert bar.isascii() == (term == "dumb")

        # A card can consume its key before the layout pass that updates NAV.
        await pilot.press("enter")
        await pilot.pause()
        assert f"{enter} fold" in _bar(app) and "s expand" in _bar(app)
        await pilot.press("space")
        await pilot.pause()
        assert f"{enter} open" in _bar(app) and "s toggle" in _bar(app)
        await pilot.press("s")
        await pilot.pause()
        assert app.focused is cell
        assert f"{enter} expand" in _bar(app) and "s toggle" in _bar(app)


@pytest.mark.asyncio
async def test_stdout_label_and_child_hints(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "dumb")
    app = _app(
        SandboxCellItem(
            item_id="cell",
            turn_id="t",
            cell_number=1,
            state="completed",
            stdout_text="printed\n" * 45,
            calls=[
                SandboxChildCall(
                    call_id="call", tool_name="fetch", state="completed", full_result="child"
                )
            ],
        )
    )
    async with app.run_test(size=(80, 64)) as pilot:
        # Let the transcript settle before focusing the card releases its bottom anchor.
        await pilot.pause()
        cell = app.query_one(SandboxCellWidget)
        cell.focus()
        await pilot.pause()
        bar = _bar(app)
        assert "enter fold" in bar and "s expand" in bar and "o stdout" in bar
        assert "c code" not in bar and "r result" not in bar
        assert await pilot.click("#sbx-stdout-lbl")
        assert isinstance(app.focused, SandboxStdoutWidget)
        assert "enter fold" in _bar(app) and "c stdout" in _bar(app)

        await pilot.press("up")
        assert isinstance(app.focused, SandboxChildWidget)
        bar = _bar(app)
        assert "enter open" in bar and "c result" in bar
        assert "stdout" not in bar and "s toggle" not in bar
        await pilot.press("enter")
        await pilot.pause()
        assert "enter fold" in _bar(app)


@pytest.mark.asyncio
async def test_tool_promotion_and_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TERM", "dumb")
    app = _app(
        ToolRowItem(item_id="tool", turn_id="t", state="completed", result_text="line\n" * 50),
        ToolRowItem(
            item_id="edit",
            turn_id="t",
            state="completed",
            result_text="saved",
            file_edit=FileEditPreview(
                kind="edit",
                paths=("app.py",),
                added_lines=1,
                removed_lines=1,
                hunk_count=1,
                diff_lines=("-old", "+new"),
                summary="+1 -1",
            ),
        ),
    )
    async with app.run_test(size=(80, 64)) as pilot:
        tool, edit = app.query(ToolRowWidget)
        tool.focus()
        await pilot.pause()
        assert not app._sticky_bottom
        assert "enter expand" in _bar(app) and "c result" in _bar(app)
        body = tool.query_one("#tool-body", PayloadStatic)
        assert await pilot.click(tool.query_one("#tool-header"))
        assert body.display and str(body.render()) == tool.item.result_text.rstrip()
        assert "enter fold" in _bar(app)
        await pilot.press("enter")
        await pilot.pause()
        assert app.focused is tool and not body.display
        assert "enter open" in _bar(app)
        await pilot.press("down")
        assert app.focused is edit
        assert "c patch" in _bar(app) and "c result" not in _bar(app)


@pytest.mark.asyncio
async def test_rollup_offers_no_copy_and_short_result_folds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TERM", "dumb")
    app = _app(
        SandboxCellItem(
            item_id="cell", turn_id="t", cell_number=1, state="completed", return_text="short"
        )
    )
    app.disclosure = "minimal"
    async with app.run_test(size=(80, 24)) as pilot:
        app.query_one(MinimalRollupWidget).focus()
        await pilot.pause()
        assert "enter open" in _bar(app) and "copy" not in _bar(app)
        await pilot.press("right", "down", "enter")
        await pilot.pause()
        assert isinstance(app.focused, SandboxCellWidget)
        bar = _bar(app)
        assert "enter fold" in bar and "r result" in bar
        assert "stdout" not in bar and "s toggle" not in bar and "c code" not in bar


@pytest.mark.asyncio
async def test_response_copy_preserves_markdown_focus_and_draft(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copied: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.live.workbench_app.copy_text_pure", lambda s: copied.append(s) or True
    )
    markdown = "A **reply** with code:\n\n```python\nif True:\n    print(1)\n```\n\nDone."
    app = _app(
        AssistantProseItem("first", "t", markdown_text="Earlier reply", finalized=True),
        AssistantProseItem("last", "t", markdown_text=markdown, finalized=True),
        AssistantProseItem("empty", "t", markdown_text="  "),
        AssistantProseItem("notice", "t", markdown_text="Not copyable", copyable=False),
    )
    async with app.run_test(size=(90, 32)) as pilot:
        await pilot.pause()
        composer = app.query_one("#composer-input")
        first, last, *_ = app.query(AssistantProseWidget)
        assert await pilot.click(last.query(PayloadStatic).first())
        assert app.focused is composer
        app.set_buffer_with_caret("keep this draft", 4)
        await pilot.press("shift+up")
        await pilot.pause()
        assert app.focused is last
        assert first.has_class("nav-dimmed") and not last.has_class("nav-dimmed")
        bar = _bar(app)
        assert "NAV 2/2" in bar and "c response" in bar
        assert "enter" not in bar and "⏎" not in bar
        await pilot.press("c")
        await pilot.pause()
        assert copied == [markdown]
        assert app.focused is last
        await pilot.press("up", "c")
        assert app.focused is first
        assert copied == [markdown, "Earlier reply"]
        await pilot.press("down", "escape")
        assert app.focused is composer
        assert app.get_buffer() == "keep this draft" and app.get_caret() == 4


@pytest.mark.asyncio
async def test_response_copy_tracks_streaming_text(monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.live.workbench_app.copy_text_pure", lambda s: copied.append(s) or True
    )
    item = AssistantProseItem("reply", "t", markdown_text="First")
    app = _app(item)
    async with app.run_test(size=(44, 18)) as pilot:
        await pilot.press("shift+up")
        await pilot.pause()
        assert "c response" in _bar(app)
        await pilot.press("c")
        item.markdown_text += " and second"
        app.sync_from_store()
        await pilot.press("c")
        await pilot.pause()
        assert copied == ["First", "First and second"]


@pytest.mark.asyncio
async def test_typing_from_reply_keeps_first_character_even_for_card_shortcuts() -> None:
    app = _app(AssistantProseItem("reply", "t", markdown_text="Done", finalized=True))
    async with app.run_test() as pilot:
        composer = app.query_one("#composer-input")
        for key in ("h", "l", "s", "o", "r", "space"):
            app.set_buffer_with_caret("", 0)
            await pilot.press("shift+up")
            assert isinstance(app.focused, AssistantProseWidget)
            await pilot.press(key, "i")
            assert app.focused is composer
            assert app.get_buffer() == (" " if key == "space" else key) + "i"
