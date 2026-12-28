"""Expanded JSON is presentation, not a change to the payload."""

from __future__ import annotations

import json

import pytest

from fast_agent.ui.live.model import (
    SandboxCellItem,
    SandboxChildCall,
    SessionActivityStore,
    ToolRowItem,
    TurnRecord,
)
from fast_agent.ui.live.widgets import (
    ChromeStatic,
    MinimalRollupWidget,
    PayloadStatic,
    SandboxCellWidget,
    SandboxChildWidget,
    SandboxStdoutWidget,
    ToolRowWidget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp


def _app(item: SandboxCellItem | ToolRowItem) -> WorkbenchApp:
    store = SessionActivityStore()
    store.turns = [TurnRecord(turn_id="t", turn_number=1, agent_name="test", items=[item])]
    return WorkbenchApp(store=store)


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [53, 114])
async def test_second_call_json_and_stdout_are_aligned_independent_siblings(
    width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = json.dumps(
        {
            "items": [
                {
                    "kind": "user",
                    "counts": {"followers": 426},
                    "orgs": [{"name": f"org-{i}"} for i in range(20)],
                }
            ]
        },
        separators=(",", ":"),
    )
    item = SandboxCellItem(
        turn_id="t",
        item_id="sb",
        cell_number=1,
        state="completed",
        code='user = await whoami()\ninfo = await profile()\nprint(info["counts"])',
        stdout_text="{'followers': 426}",
        calls=[
            SandboxChildCall(call_id=name, tool_name=name, state="completed", full_result=body)
            for name, body in [("whoami", '{"signedIn":true}'), ("profile", profile)]
        ],
    )
    app = _app(item)
    app.disclosure = "minimal"
    copies: list[str] = []
    monkeypatch.setattr(app, "_copy_artifact", lambda artifact: copies.append(artifact.content))
    async with app.run_test(size=(width, 27)) as pilot:
        app.query_one(MinimalRollupWidget).focus()
        await pilot.press("enter", "down", "enter", "down", "down")
        first, second = app.query(SandboxChildWidget)
        out = app.query_one(SandboxStdoutWidget)

        def check_alignment() -> None:
            assert (
                first.query_one(ChromeStatic).content_region.x
                == second.query_one(ChromeStatic).content_region.x
                == out.label.content_region.x
            )

        assert app.focused is second
        check_alignment()
        await pilot.press("enter")
        check_alignment()
        assert second.expanded and not out.body.display
        body = second.query_one(PayloadStatic)
        assert str(body.render()) == json.dumps(json.loads(profile), indent=2)
        viewport = app.query_one("#transcript-scroll").scrollable_content_region
        assert second.query_one(ChromeStatic).region in viewport
        await pilot.press("c", "down")
        assert app.focused is out and out.label.region in viewport
        check_alignment()
        await pilot.press("enter", "c")
        assert out.body.display and second.expanded
        assert body.content_region.x == out.body.content_region.x
        assert copies == [profile, item.stdout_text]
        assert str(out.body.render()) == item.stdout_text


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["tool", "stdout", "return"])
async def test_pretty_preview_stays_bounded_and_copies_original(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = json.dumps(list(range(70)), separators=(",", ":"))
    if kind == "tool":
        app = _app(
            ToolRowItem(
                item_id="tool", turn_id="t", tool_name="list", state="completed", result_text=raw
            )
        )
    else:
        app = _app(
            SandboxCellItem(
                turn_id="t",
                item_id="sb",
                cell_number=1,
                state="completed",
                code="read()",
                stdout_text=raw if kind == "stdout" else "",
                return_text=raw if kind == "return" else "",
            )
        )
    copies: list[str] = []
    monkeypatch.setattr(app, "_copy_artifact", lambda artifact: copies.append(artifact.content))
    app.disclosure = "detail"
    async with app.run_test(size=(90, 28)) as pilot:
        card = app.query_one(
            {"tool": ToolRowWidget, "return": SandboxCellWidget, "stdout": SandboxStdoutWidget}[
                kind
            ]
        )
        card.focus()
        await pilot.pause()
        selector = {"tool": "#tool-body", "stdout": "#sbx-stdout", "return": "#sbx-result"}[kind]
        body = app.query_one(selector, PayloadStatic)
        assert card.has_result_preview()
        assert len(str(body.render()).splitlines()) == 41
        assert "32 lines omitted" in str(body.render())
        key = "r" if kind == "return" else "c"
        await pilot.press(key, "enter", key)
        assert not card.has_result_preview()
        assert str(body.render()) == json.dumps(list(range(70)), indent=2)
        assert copies == [raw, raw]
