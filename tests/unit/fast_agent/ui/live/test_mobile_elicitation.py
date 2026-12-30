"""Touch interactions on compact Workbench elicitation sheets."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from rich.cells import cell_len

from fast_agent.human_input.elicitation_validation import parse_elicitation_field_specs
from fast_agent.ui.live.model import ElicitationSheetRequest, SessionActivityStore
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.workbench_app import WorkbenchApp

if TYPE_CHECKING:
    from textual.pilot import Pilot


def _target(app: WorkbenchApp, label: str, *, footer: bool = False) -> tuple[int, int]:
    widget = app.query_one(WorkbenchSheetWidget)
    lines = app.screen._compositor.render_strips()
    for y in range(widget.region.y, widget.region.bottom):
        if label in lines[y].text and (not footer or y == widget.region.bottom - 1):
            return cell_len(lines[y].text.partition(label)[0]), y
    pytest.fail(
        f"{label!r} missing from compact sheet:\n"
        + "\n".join(strip.text for strip in lines[widget.region.y : widget.region.bottom])
    )


async def _tap(app: WorkbenchApp, pilot: Pilot, label: str, *, footer: bool = False) -> None:
    await pilot.click(offset=_target(app, label, footer=footer))
    await pilot.pause()


@pytest.mark.asyncio
async def test_mobile_form_taps_focus_and_explicit_controls_edit_and_submit() -> None:
    schema = {
        "type": "object",
        "required": ["email", "scopes", "mode"],
        "properties": {
            "email": {"type": "string", "title": "Email", "format": "email", "default": "invalid"},
            "scopes": {
                "type": "array",
                "title": "Scopes",
                "items": {"type": "string", "enum": ["Read files", "Write files"]},
            },
            "enabled": {"type": "boolean", "title": "Enabled"},
            "mode": {"type": "string", "title": "Mode", "enum": ["manual", "automatic"]},
        },
    }
    message = "Configure access to your files."
    request = ElicitationSheetRequest(
        request_id="mobile-form",
        server_name="files",
        agent_name="dev",
        message=message,
        fields=parse_elicitation_field_specs(schema, default_prompt=message),
    )
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(45, 18)) as pilot:
        task = asyncio.create_task(app.request_elicitation(request))
        await pilot.pause()
        _target(app, message)

        await _tap(app, pilot, "submit")
        assert not task.done()
        _target(app, "Invalid email format")
        # Error rows occupy different physical lines than the fields they belong to.
        await _tap(app, pilot, "selection")
        await _tap(app, pilot, "Write files")
        _target(app, "0 selected")
        await _tap(app, pilot, "toggle")
        _target(app, "1 selected")

        await _tap(app, pilot, "next field")
        await _tap(app, pilot, "toggle")
        _target(app, "yes")
        await _tap(app, pilot, "next field")
        await _tap(app, pilot, "→")
        _target(app, "manual")
        await _tap(app, pilot, "→")
        _target(app, "automatic")
        assert not task.done()

        # Keyboard text entry still targets the tapped field, not the composer.
        await _tap(app, pilot, "Email")
        await pilot.press("ctrl+u", *"dev@example.com")
        await _tap(app, pilot, "submit")
        answer = await asyncio.wait_for(task, timeout=2)
        assert answer.action == "accept"
        assert answer.data == {
            "email": "dev@example.com",
            "scopes": ["Write files"],
            "enabled": True,
            "mode": "automatic",
        }


@pytest.mark.asyncio
async def test_mobile_multiline_focus_and_decline_at_nonfinal_caret() -> None:
    message = "Add notes."
    schema = {
        "type": "object",
        "properties": {
            "notes": {
                "title": "Notes",
                "type": "string",
                "x-multiline": True,
                "default": "first line\nsecond line\nthird line",
            }
        },
    }
    request = ElicitationSheetRequest(
        request_id="mobile-multiline",
        server_name="files",
        agent_name="dev",
        message=message,
        fields=parse_elicitation_field_specs(schema, default_prompt=message),
    )
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(45, 18)) as pilot:
        task = asyncio.create_task(app.request_elicitation(request))
        await pilot.pause()
        await _tap(app, pilot, "second line")
        await pilot.press("home", "X")
        _target(app, "Xsecond line")
        assert not task.done()

        # Ctrl+D would delete at this caret. Tapping Decline must actually decline.
        await pilot.press("ctrl+d")
        _target(app, "Xecond line")
        await _tap(app, pilot, "decline")
        answer = await asyncio.wait_for(task, timeout=2)
        assert answer.action == "decline"
        assert answer.data is None


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [(40, 16), (45, 18), (48, 18)])
async def test_mobile_url_consent_link_copy_review_accept_or_cancel(size: tuple[int, int]) -> None:
    copied: list[str] = []
    url = "https://accounts.example.com/authorize/device"
    request = ElicitationSheetRequest(
        request_id="mobile-url",
        server_name="files",
        agent_name="dev",
        message="Open this page in your browser to authorize access to your files.",
        mode="url",
        url=url,
    )
    app = WorkbenchApp(
        store=SessionActivityStore(),
        default_agent="dev",
        copy_fn=lambda value: copied.append(value) or True,
    )
    async with app.run_test(size=size) as pilot:
        task = asyncio.create_task(app.request_elicitation(request))
        await pilot.pause()
        body = app.query_one(WorkbenchSheetWidget).query_one(".wb-sheet-body")
        assert any(
            segment.style and segment.style.link == url
            for y in range(body.size.height)
            for segment in body.render_line(y)
        )
        _target(app, "Open this page in your browser")
        await _tap(app, pilot, "accounts.example.com")
        assert copied == [] and not task.done()
        await _tap(app, pilot, "copy")
        assert copied == [url]
        assert not task.done()

        review_offset = _target(app, "review", footer=True)
        await _tap(app, pilot, "review", footer=True)
        assert not task.done()
        await pilot.click(offset=review_offset)
        assert not task.done()
        await _tap(app, pilot, "accept", footer=True)
        assert (await asyncio.wait_for(task, timeout=2)).action == "accept"

        task = asyncio.create_task(app.request_elicitation(request))
        await pilot.pause()
        await _tap(app, pilot, "cancel")
        assert (await asyncio.wait_for(task, timeout=2)).action == "cancel"
        assert copied == [url]


@pytest.mark.asyncio
async def test_mobile_long_form_question_pages_preserve_input() -> None:
    request = ElicitationSheetRequest(
        request_id="long",
        server_name="files",
        agent_name="dev",
        message="\n".join(f"Permission {i:02}" for i in range(22)),
        fields=parse_elicitation_field_specs(None),
    )
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(45, 18)) as pilot:
        task = asyncio.create_task(app.request_elicitation(request))
        await pilot.pause()
        first = _target(app, "Permission 00")
        await pilot.press(*"ready")
        await _tap(app, pilot, "PgUp")
        _target(app, "Permission 21")
        await _tap(app, pilot, "PgDn")
        assert _target(app, "Permission 00") == first
        await _tap(app, pilot, "submit")
        answer = await asyncio.wait_for(task, timeout=2)
        assert answer.data == {"response": "ready"}
