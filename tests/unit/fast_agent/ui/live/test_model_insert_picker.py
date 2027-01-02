"""Exercise the shared insert picker through the live host shortcuts without provider I/O."""

from __future__ import annotations

import asyncio
from io import StringIO
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from fast_agent.config import Settings
from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live import model_picker_sheet
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.sheet_host import KeyEvent, SheetFrame, SheetStep, TextEvent
from fast_agent.ui.live.stream_session import StreamSession, TerminalInputParser
from fast_agent.ui.live.widgets import LiveComposer
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.model_picker_common import (
    ModelPickerSnapshot,
    ProviderActivation,
    ProviderOption,
)
from fast_agent.ui.prompt.model_completion import ModelCompletionIndex

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.ui.live.sheet_host import InputEvent

MODEL = "responses.gpt-5?reasoning=medium"


@pytest.fixture
def picker_catalog(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path | None, Path | None]]:
    snapshots: list[tuple[Path | None, Path | None]] = []

    def build_snapshot(
        config_path: Path | None, *, start_path: Path | None = None, **_: Any
    ) -> ModelPickerSnapshot:
        snapshots.append((config_path, start_path))
        return ModelPickerSnapshot(
            providers=(
                ProviderOption(
                    provider=Provider.RESPONSES,
                    active=True,
                    credential_label="api key",
                    curated_entries=(
                        CatalogModelEntry(alias="gpt-five", model=MODEL, current=True),
                    ),
                ),
            ),
            config_payload={},
        )

    monkeypatch.setattr(model_picker_sheet, "build_snapshot", build_snapshot)
    return snapshots


@pytest.fixture
def inline_catalog(monkeypatch: pytest.MonkeyPatch) -> Mock:
    load = Mock(return_value=())
    monkeypatch.setattr(ModelCompletionIndex, "_load", load)
    return load


@pytest.mark.asyncio
async def test_workbench_insert_replaces_reference_and_does_not_switch(
    picker_catalog: list[tuple[Path | None, Path | None]],
    inline_catalog: Mock,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = Settings()
    settings._config_file = str(tmp_path / "fast-agent.yaml")
    settings._fast_agent_home = str(tmp_path / ".fast-agent")
    app = WorkbenchApp(settings=settings)
    app.store.world.model = "unchanged-chat-model"
    dispatched: list[str] = []
    monkeypatch.setattr(app, "_enqueue_or_run", dispatched.append)
    async with app.run_test(size=(110, 32)) as pilot:
        composer = app.query_one(LiveComposer)
        # The trigger does not occur at end-of-line; preserve everything after the caret.
        draft = "Review using ^m:gpt-fivehere"
        composer.apply_external_edit(draft, cursor=len("Review using ^m:gpt-five"))
        assert picker_catalog == []
        await pilot.press("ctrl+x", "i")
        await pilot.pause()
        assert app._open_sheet() is not None
        await pilot.press("escape", "escape")
        await pilot.pause()
        assert composer.text == draft
        assert app._open_sheet() is None

        await pilot.press("ctrl+x", "i")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert composer.text == f"Review using {MODEL} here"
        assert app._open_sheet() is None

        # The ^m: draft may already have scheduled an inline lookup before Ctrl+X i.
        # Opening the picker in ordinary prose must work without that lookup.
        inline_catalog.reset_mock()
        prose = "Summarize what the model returned"
        composer.apply_external_edit(prose, cursor=len(prose))
        await pilot.press("ctrl+x", "i")
        await pilot.pause()
        await pilot.press("enter")
        await pilot.pause()
        assert composer.text == f"{prose} {MODEL} "

    inline_catalog.assert_not_called()
    assert picker_catalog == [(tmp_path / "fast-agent.yaml", tmp_path)] * 3
    assert app.store.world.model == "unchanged-chat-model"
    assert app.store.recent_models == []
    assert dispatched == []


@pytest.mark.asyncio
async def test_workbench_insert_can_activate_provider_without_switching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = "codexresponses.gpt-5.4"
    activated: list[ProviderActivation] = []

    async def activate(action: ProviderActivation) -> bool:
        activated.append(action)
        return True

    def build_snapshot(*_: Any, **__: Any) -> ModelPickerSnapshot:
        return ModelPickerSnapshot(
            providers=(
                ProviderOption(
                    provider=Provider.CODEX_RESPONSES,
                    active=bool(activated),
                    credential_label="OAuth" if activated else None,
                    curated_entries=(
                        CatalogModelEntry(alias="gpt-5.4", model=model, current=True),
                    ),
                ),
            ),
            config_payload={},
        )

    monkeypatch.setattr(model_picker_sheet, "build_snapshot", build_snapshot)
    app = WorkbenchApp(settings=Settings())
    monkeypatch.setattr(app.command_io, "activate_model_provider", activate)
    app.store.world.model = "anthropic.claude-haiku-4-5"
    async with app.run_test(size=(110, 32)) as pilot:
        composer = app.query_one(LiveComposer)
        composer.set_text("Delegate using ")
        await pilot.press("ctrl+x", "i")
        await pilot.pause()
        assert not activated
        await pilot.press("enter")
        await pilot.pause()
        assert [action.provider for action in activated] == [Provider.CODEX_RESPONSES]
        assert composer.text == "Delegate using "
        await pilot.press("enter")
        await pilot.pause()
        assert composer.text == f"Delegate using {model} "
    assert app.store.world.model == "anthropic.claude-haiku-4-5"
    assert app.store.recent_models == []


@pytest.mark.asyncio
async def test_scrollback_insert_uses_its_own_recents_and_does_not_dispatch(
    picker_catalog: list[tuple[Path | None, Path | None]],
    inline_catalog: Mock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = SessionActivityStore()
    store.record_recent_model("anthropic.claude-haiku-4-5")
    store.world.model = "unchanged-chat-model"
    dispatched: list[str] = []

    async def immediate_slash(raw: str) -> None:
        dispatched.append(raw)

    session = StreamSession(
        store,
        settings=Settings(),
        output_stream=StringIO(),
        cols=110,
        immediate_slash_handler=immediate_slash,
    )
    recent_args: list[tuple[str, ...]] = []
    run_picker = model_picker_sheet.run_live_model_selection

    async def capture_picker_args(*args: Any, **kwargs: Any) -> str | None:
        recent_args.append(tuple(kwargs["recent_models"]))
        return await run_picker(*args, **kwargs)

    monkeypatch.setattr(model_picker_sheet, "run_live_model_selection", capture_picker_args)
    assert picker_catalog == []
    for _ in range(2):
        session.set_buffer("^delegate:gpt-five")
        await session.handle_event(KeyEvent("ctrl_x"))
        await session.handle_event(TextEvent("i"))
        async with asyncio.timeout(2):
            while session._active_sheet is None:
                await asyncio.sleep(0.01)
        await session.handle_event(KeyEvent("enter"))
        async with asyncio.timeout(2):
            while session._active_sheet is not None:
                await asyncio.sleep(0.01)
        assert session.buffer == f"Delegate to Herdr workers using {MODEL}: "

    inline_catalog.assert_not_called()
    assert recent_args == [(), (MODEL,)]
    assert store.recent_models == ["anthropic.claude-haiku-4-5"]
    assert store.world.model == "unchanged-chat-model"
    assert dispatched == []


@pytest.mark.asyncio
async def test_scrollback_picker_keys_are_forwarded_without_chat_shortcuts() -> None:
    received: list[InputEvent] = []
    chat_actions: list[str] = []

    class ProbeSheet:
        def frame(self) -> SheetFrame:
            return SheetFrame(title="Key probe")

        def handle(self, event: InputEvent) -> SheetStep[None]:
            received.append(event)
            return SheetStep(done=event == KeyEvent("escape"))

    def cycle_reasoning() -> None:
        chat_actions.append("reasoning")

    session = StreamSession(
        SessionActivityStore(), output_stream=StringIO(), on_cycle_reasoning=cycle_reasoning
    )
    session.set_buffer("unchanged")
    task = asyncio.create_task(session.run_sheet(ProbeSheet()))
    async with asyncio.timeout(2):
        while session._active_sheet is None:
            await asyncio.sleep(0.01)
    parser = TerminalInputParser()
    for event in parser.feed(b"\x1b[17;2~\x13\x186\x1b[17~"):
        await session.handle_event(event)
    assert received == [
        KeyEvent("shift_f6"),
        KeyEvent("ctrl_s"),
        KeyEvent("ctrl_x"),
        TextEvent("6"),
        KeyEvent("f6"),
    ]
    assert session.buffer == "unchanged"
    assert chat_actions == []
    await session.handle_event(KeyEvent("escape"))
    await task
