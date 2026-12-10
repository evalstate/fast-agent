from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

import pytest
from textual.app import App, ComposeResult

import fast_agent.ui.live.widgets as widgets
from fast_agent.ui.live.model import AssistantProseItem
from fast_agent.ui.live.widgets import (
    AssistantProseWidget,
    ExpandableCard,
    LifecycleWhisperWidget,
    MinimalRollupWidget,
    PeerCardWidget,
    ReasoningWidget,
    SandboxCellWidget,
    SubagentGroupWidget,
    ToolRowWidget,
    TurnReceiptWidget,
    UserPromptWidget,
)

if TYPE_CHECKING:
    from rich.text import Text


class _ProseHostApp(App[None]):
    def __init__(self, item: AssistantProseItem) -> None:
        super().__init__()
        self._item = item

    def compose(self) -> ComposeResult:
        yield AssistantProseWidget(self._item, id="prose")


@pytest.mark.asyncio
async def test_assistant_prose_completed_segments_not_rerendered_or_updated_on_streaming_delta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Appending text to the trailing segment must not re-render or .update() completed segments."""
    cursor_state = {"visible": True}
    monkeypatch.setattr(widgets, "_flashing_cursor_visible", lambda: cursor_state["visible"])

    initial_md = (
        "Intro paragraph.\n\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n\n"
        "Trailing text"
    )
    item = AssistantProseItem(
        item_id="prose-1",
        turn_id="turn-1",
        markdown_text=initial_md,
        streaming=True,
        finalized=False,
    )
    app = _ProseHostApp(item)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        prose = app.query_one("#prose", AssistantProseWidget)
        # Expect 4 segments: prose(0), fence_hdr(1), fence_code(2), prose(3)
        assert len(prose._segment_widgets) == 4
        initial_widgets = list(prose._segment_widgets)

        prose_calls: list[str] = []
        code_calls: list[str] = []
        rule_calls: list[str] = []
        orig_render_prose = widgets._render_markdown_prose_text
        orig_highlight = widgets.highlight_code_ansi16
        orig_rule = widgets._build_live_code_rule

        def spy_prose(text: str, *args: object, **kwargs: object) -> Text:
            prose_calls.append(text)
            return orig_render_prose(text, *args, **kwargs)  # type: ignore[arg-type]

        def spy_highlight(code: str, *args: object, **kwargs: object) -> Text:
            code_calls.append(code)
            return orig_highlight(code, *args, **kwargs)  # type: ignore[arg-type]

        def spy_rule(label: str, *args: object, **kwargs: object) -> Text:
            rule_calls.append(label)
            return orig_rule(label, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(widgets, "_render_markdown_prose_text", spy_prose)
        monkeypatch.setattr(widgets, "highlight_code_ansi16", spy_highlight)
        monkeypatch.setattr(widgets, "_build_live_code_rule", spy_rule)

        update_counts = [0, 0, 0, 0]
        for idx, seg_w in enumerate(initial_widgets):
            orig_update = seg_w.update

            def _make_spy(i: int, fn: object) -> object:
                def _spy(*args: object, **kwargs: object) -> object:
                    update_counts[i] += 1
                    return fn(*args, **kwargs)  # type: ignore[operator]

                return _spy

            monkeypatch.setattr(seg_w, "update", _make_spy(idx, orig_update))

        # Stream new text into the trailing prose segment
        item.markdown_text = initial_md + " with more streaming tokens."
        prose.refresh_from_item(item)
        await pilot.pause()

        # Completed segments (0, 1, 2) were neither re-rendered nor .update()d
        assert code_calls == []
        assert rule_calls == []
        assert len(prose_calls) == 1
        assert "more streaming tokens" in prose_calls[0]
        assert update_counts == [0, 0, 0, 1]
        assert prose._segment_widgets == initial_widgets


@pytest.mark.asyncio
async def test_assistant_prose_cursor_blink_only_updates_live_trailing_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """tick_animation cursor blink must only re-render and .update() the trailing segment."""
    cursor_state = {"visible": True}
    monkeypatch.setattr(widgets, "_flashing_cursor_visible", lambda: cursor_state["visible"])

    md = (
        "First paragraph.\n\n"
        "```python\nx = 1\n```\n\n"
        "Second paragraph still streaming"
    )
    item = AssistantProseItem(
        item_id="prose-blink",
        turn_id="turn-1",
        markdown_text=md,
        streaming=True,
        finalized=False,
    )
    app = _ProseHostApp(item)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        prose = app.query_one("#prose", AssistantProseWidget)
        assert len(prose._segment_widgets) == 4

        code_calls: list[str] = []
        prose_calls: list[str] = []
        orig_highlight = widgets.highlight_code_ansi16
        orig_render_prose = widgets._render_markdown_prose_text

        monkeypatch.setattr(
            widgets,
            "highlight_code_ansi16",
            lambda code, *a, **kw: (code_calls.append(code), orig_highlight(code, *a, **kw))[1],
        )
        monkeypatch.setattr(
            widgets,
            "_render_markdown_prose_text",
            lambda text, *a, **kw: (
                prose_calls.append(text),
                orig_render_prose(text, *a, **kw),
            )[1],
        )

        update_counts = [0, 0, 0, 0]
        for idx, seg_w in enumerate(prose._segment_widgets):
            orig_update = seg_w.update

            def _make_spy(i: int, fn: object) -> object:
                def _spy(*args: object, **kwargs: object) -> object:
                    update_counts[i] += 1
                    return fn(*args, **kwargs)  # type: ignore[operator]

                return _spy

            monkeypatch.setattr(seg_w, "update", _make_spy(idx, orig_update))

        # Toggle cursor off -> tick_animation
        cursor_state["visible"] = False
        prose.tick_animation(1)
        await pilot.pause()

        # Toggle cursor back on -> tick_animation
        cursor_state["visible"] = True
        prose.tick_animation(2)
        await pilot.pause()

        assert code_calls == []
        assert len(prose_calls) == 2
        assert all("Second paragraph" in txt for txt in prose_calls)
        assert update_counts == [0, 0, 0, 2]


@pytest.mark.asyncio
async def test_assistant_prose_appending_new_fence_preserves_completed_prefix_widgets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opening a new fence while streaming appends suffix widgets without remounting completed prefix."""
    monkeypatch.setattr(widgets, "_flashing_cursor_visible", lambda: True)

    item = AssistantProseItem(
        item_id="prose-grow",
        turn_id="turn-1",
        markdown_text="Completed intro.\n\n```python\na = 1\n```\n\nMiddle prose.",
        streaming=True,
        finalized=False,
    )
    app = _ProseHostApp(item)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        prose = app.query_one("#prose", AssistantProseWidget)
        assert len(prose._segment_widgets) == 4
        completed_prefix = list(prose._segment_widgets[:3])

        code_calls: list[str] = []
        orig_highlight = widgets.highlight_code_ansi16
        monkeypatch.setattr(
            widgets,
            "highlight_code_ansi16",
            lambda code, *a, **kw: (code_calls.append(code), orig_highlight(code, *a, **kw))[1],
        )

        # Append a new streaming code fence
        item.markdown_text += "\n\n```typescript\nconst y = 2;"
        prose.refresh_from_item(item)
        await pilot.pause()

        assert len(prose._segment_widgets) == 6
        # Completed prefix widgets were preserved in place (not destroyed/remounted)
        assert prose._segment_widgets[:3] == completed_prefix
        # Only the newly added TypeScript fence was highlighted; Python fence was cached
        assert code_calls == ["const y = 2;"]


def test_assistant_prose_segment_cache_invalidates_on_cols_subdued_and_no_color(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Segment cache key must include cols, subdued, and NO_COLOR."""
    item = AssistantProseItem(
        item_id="prose-cfg",
        turn_id="turn-1",
        markdown_text="Hello **world**\n\n```python\nx = 1\n```",
        streaming=False,
        finalized=True,
    )
    w = AssistantProseWidget(item)
    code_calls: list[str] = []
    prose_calls: list[str] = []
    orig_highlight = widgets.highlight_code_ansi16
    orig_render_prose = widgets._render_markdown_prose_text
    monkeypatch.setattr(
        widgets,
        "highlight_code_ansi16",
        lambda code, *a, **kw: (code_calls.append(code), orig_highlight(code, *a, **kw))[1],
    )
    monkeypatch.setattr(
        widgets,
        "_render_markdown_prose_text",
        lambda text, *a, **kw: (prose_calls.append(text), orig_render_prose(text, *a, **kw))[1],
    )

    monkeypatch.delenv("NO_COLOR", raising=False)
    w._build_rendered_segments(item, cols=80, cursor_on=False)
    assert len(prose_calls) == 1
    assert len(code_calls) == 1

    # Identical call hits cache completely
    w._build_rendered_segments(item, cols=80, cursor_on=False)
    assert len(prose_calls) == 1
    assert len(code_calls) == 1

    # Width change invalidates cache
    w._build_rendered_segments(item, cols=100, cursor_on=False)
    assert len(prose_calls) == 2
    assert len(code_calls) == 2

    # Subdued change invalidates cache
    w._subdued = True
    w._build_rendered_segments(item, cols=100, cursor_on=False)
    assert len(prose_calls) == 3
    assert len(code_calls) == 3

    # NO_COLOR change invalidates cache
    monkeypatch.setenv("NO_COLOR", "1")
    w._build_rendered_segments(item, cols=100, cursor_on=False)
    assert len(prose_calls) == 4
    assert len(code_calls) == 4


def test_expandable_card_hierarchy_and_uniform_refresh_from_item_signatures() -> None:
    """All six expandable card widgets inherit ExpandableCard and item widgets accept disclosure."""
    for card_cls in (
        SandboxCellWidget,
        ToolRowWidget,
        ReasoningWidget,
        PeerCardWidget,
        SubagentGroupWidget,
        MinimalRollupWidget,
    ):
        assert issubclass(card_cls, ExpandableCard)
        assert card_cls.can_focus is True

    for item_widget_cls in (
        UserPromptWidget,
        SandboxCellWidget,
        ToolRowWidget,
        ReasoningWidget,
        AssistantProseWidget,
        PeerCardWidget,
        LifecycleWhisperWidget,
        TurnReceiptWidget,
        SubagentGroupWidget,
    ):
        sig = inspect.signature(item_widget_cls.refresh_from_item)
        assert "disclosure" in sig.parameters, f"{item_widget_cls.__name__} missing disclosure kwarg"
        assert sig.parameters["disclosure"].default is None
