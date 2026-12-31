"""Touch contracts for review and OAuth sheets in a phone-sized Workbench."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from rich.cells import cell_len
from textual import events

from fast_agent.human_input.tool_review_prompt import ToolReviewItem, ToolReviewRequest
from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest
from fast_agent.plugins.models import PluginToolCall
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.oauth_sheet import OAuthCallbackSheet
from fast_agent.ui.live.review_sheet import ToolReviewSheet
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp

if TYPE_CHECKING:
    from textual.pilot import Pilot
    from textual.widget import Widget


def _sheet_text(body: Widget) -> str:
    return "\n".join(body.render_line(y).text for y in range(body.size.height))


def _target(body: Widget, label: str) -> tuple[int, int]:
    for y in range(body.size.height):
        line = body.render_line(y).text
        if label in line:
            return cell_len(line[: line.index(label)]), y
    pytest.fail(f"{label!r} not visible:\n{_sheet_text(body)}")


async def _tap(pilot: Pilot, body: Widget, label: str) -> None:
    assert await pilot.click(body, offset=_target(body, label))


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(45, 18), (40, 16), (48, 18)])
async def test_review_touch_inspects_arguments_and_records_only_explicit_actions(
    size: tuple[int, int],
) -> None:
    # This is only displayed, never run. The relevant tail is far off the right
    # edge of the first line, and can only be reached by scrolling wrapped args.
    command = f"printf '%s' {'x' * 210} && echo TAIL-TO-INSPECT"
    items = (
        ToolReviewItem(
            call=PluginToolCall(id="one", name="bash", arguments={"command": command}),
            reason="Check the proposed command",
        ),
        ToolReviewItem(
            call=PluginToolCall(id="two", name="write_file", arguments={"path": "draft.txt"}),
            reason="Check the proposed file",
        ),
    )
    sheet = ToolReviewSheet(ToolReviewRequest("guard", "dev", items))
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=size) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet, kind="blocking"))
        await pilot.pause()
        widget = app.query_one(WorkbenchSheetWidget)
        body = widget.query_one(".wb-sheet-body")

        detail = widget.query_one(".wb-sheet-detail")
        assert "Check the proposed command" in _sheet_text(detail)
        assert "TAIL-TO-INSPECT" not in _sheet_text(detail)
        await _tap(pilot, body, "bash")
        assert sheet.cursor == 0 and not task.done()
        for _ in range(12):
            # The argument itself may span two visible lines.
            if "TAIL-TO-INSPECT" in "".join(
                line.strip() for line in _sheet_text(detail).splitlines()
            ):
                break
            await _tap(pilot, body, "Args ↓")
        else:
            pytest.fail("Couldn't scroll to the end of the tool argument")
        assert sheet.cursor == 0 and not task.done()

        await _tap(pilot, body, "Next")
        assert sheet.cursor == 1
        assert "Check the proposed file" in _sheet_text(detail)
        await _tap(pilot, body, "Note")
        assert "sent to model" in _sheet_text(body)
        widget.post_message(events.Paste("don't save this draft note"))
        await pilot.pause()
        await _tap(pilot, body, "back")
        assert sheet.cursor == 1 and not task.done()

        await _tap(pilot, body, "Note")
        assert "draft note" not in _sheet_text(body)
        widget.post_message(events.Paste("Please check the filename."))
        await pilot.pause()
        await _tap(pilot, body, "Deny + note")
        assert sheet.cursor == 0 and not task.done()

        await _tap(pilot, body, "Approve")
        result = await asyncio.wait_for(task, timeout=2)
        assert result.decisions["one"].verdict == "approve"
        assert result.decisions["two"].verdict == "deny_with_note"
        assert result.decisions["two"].note == "Please check the filename."


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(45, 18), (40, 16), (48, 18)])
async def test_oauth_touch_requires_explicit_mismatch_confirmation(size: tuple[int, int]) -> None:
    auth_url = "https://login.example.test:8443/authorize?state=isolated-auth-secret"
    redirect = "http://localhost:1234/cb"
    request = OAuthCallbackPromptRequest("test", auth_url, redirect, None, "")
    copied: list[str] = []

    def copy_url(url: str) -> bool:
        copied.append(url)
        return True

    sheet = OAuthCallbackSheet(request, copy_fn=copy_url)
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=size) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet, kind="blocking"))
        await pilot.pause()
        widget = app.query_one(WorkbenchSheetWidget)
        body = widget.query_one(".wb-sheet-body")

        visible = _sheet_text(body)
        assert "login.example.test:8443" in visible
        assert "isolated-auth-secret" not in visible
        assert any(
            segment.style and segment.style.link == auth_url
            for y in range(body.size.height)
            for segment in body.render_line(y)
        )
        await _tap(pilot, body, "login.example.test")
        assert copied == [] and not task.done()
        await _tap(pilot, body, "Copy link")
        assert copied == [auth_url]
        assert not task.done()

        callback = "http://localhost:4321/cb?code=isolated-test-code&state=test"
        widget.post_message(events.Paste(callback))
        await pilot.pause()
        x, y = _target(body, "Submit")
        submit_offset = (body.region.x + x, body.region.y + y)
        await _tap(pilot, body, "Submit")
        assert "Callback URL mismatch" in _sheet_text(body)
        assert redirect in _sheet_text(body)
        assert not task.done()

        # A repeated tap at the Submit target must not approve the override.
        await pilot.click(offset=submit_offset)
        assert not task.done()
        await _tap(pilot, body, "Use anyway")
        assert await asyncio.wait_for(task, timeout=2) == callback
