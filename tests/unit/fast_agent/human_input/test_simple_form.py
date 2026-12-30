from __future__ import annotations

import asyncio

import pytest

from fast_agent.human_input.elicitation_handler import use_live_elicitation_prompt
from fast_agent.human_input.form_fields import FormSchema, string
from fast_agent.human_input.simple_form import ask, form, form_sync
from fast_agent.ui.live import standalone
from fast_agent.ui.live.model import ElicitationResponsePayload, ElicitationSheetRequest
from fast_agent.ui.live.sheet_host import ElicitationInteractiveSheet, KeyEvent, TextEvent


def test_simple_form_sets_title_and_hides_server_name(monkeypatch) -> None:
    async def answer(sheet: ElicitationInteractiveSheet):
        frame = sheet.frame()
        assert frame.title == "Display Settings"
        assert frame.prompt == "Editing: /tmp/fastagent.config.yaml"
        assert not any(hint.key == "ctrl+x" for hint in frame.hints)
        sheet.handle(TextEvent("Ada"))
        result = sheet.handle(KeyEvent("enter"))
        assert result and result.done
        return result.result

    monkeypatch.setattr(standalone, "run_standalone_sheet", answer)
    result = form_sync(
        FormSchema(name=string(title="Name", description="Your name")).required("name"),
        message="Editing: /tmp/fastagent.config.yaml",
        title="Display Settings",
    )
    assert result == {"name": "Ada"}


@pytest.mark.asyncio
async def test_current_live_host_handles_async_and_worker_forms_on_its_loop() -> None:
    owner = asyncio.get_running_loop()
    entered = False

    async def respond(request: ElicitationSheetRequest) -> ElicitationResponsePayload:
        nonlocal entered
        assert not entered
        entered = True
        assert asyncio.get_running_loop() is owner
        await asyncio.sleep(0.01)
        assert request.server_name == "" and not request.can_disable_server
        entered = False
        return ElicitationResponsePayload(action="accept", data={"name": request.message})

    schema = FormSchema(name=string())
    with use_live_elicitation_prompt(respond):
        with pytest.raises(RuntimeError, match="await form"):
            form_sync(schema)
        results = await asyncio.wait_for(
            asyncio.gather(ask(schema, "async"), asyncio.to_thread(form_sync, schema, "thread")),
            timeout=5,
        )
        assert results == [{"name": "async"}, {"name": "thread"}]


@pytest.mark.asyncio
async def test_simple_form_respects_schema_title_and_cancel(monkeypatch) -> None:
    async def cancel(sheet: ElicitationInteractiveSheet):
        assert sheet.frame().title == "Review"
        return None

    monkeypatch.setattr(standalone, "run_standalone_sheet", cancel)
    assert await form({"title": "Review", "properties": {}}, title="Default") is None
