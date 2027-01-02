"""Keyboard, touch, layout and async selection contracts for the shared model picker."""

from __future__ import annotations

import ast
import asyncio
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from rich.cells import cell_len

from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_picker_sheet import (
    ModelPickerOutcome,
    ModelPickerSheet,
    run_live_model_selection,
)
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    KeyEvent,
    PasteEvent,
    SheetHost,
    SheetStep,
    TextEvent,
    layout_frame,
)
from fast_agent.ui.live.startup_model_picker import StartupModelPickerApp
from fast_agent.ui.live.styles import UNICODE_GLYPHS
from fast_agent.ui.model_picker_common import (
    ModelPickerSnapshot,
    ProviderActivation,
    ProviderOption,
)
from fast_agent.ui.model_picker_state import (
    ModelPickerController,
    StartupSession,
)


def _make_snapshot(
    *,
    copilot_active: bool = False,
    include_overlays: bool = False,
) -> ModelPickerSnapshot:
    providers: list[ProviderOption] = []
    if include_overlays:
        providers.append(
            ProviderOption(
                provider=None,
                active=True,
                curated_entries=(
                    CatalogModelEntry(
                        alias="local-qwen",
                        model="llamacpp.qwen3-coder-30b",
                        current=True,
                        local=True,
                        description="Local Qwen3 coder overlay",
                    ),
                ),
                key="overlays",
                display_name="Overlays",
                overlay_group=True,
            )
        )
    else:
        providers.append(
            ProviderOption(
                provider=None,
                active=False,
                curated_entries=(),
                key="overlays",
                display_name="Overlays",
                overlay_group=True,
            )
        )

    providers.extend(
        [
            ProviderOption(
                provider=Provider.ANTHROPIC,
                active=True,
                credential_label="env",
                curated_entries=(
                    CatalogModelEntry(
                        alias="opus",
                        model="anthropic.claude-opus-4-6",
                        current=True,
                        description="Flagship reasoning model",
                    ),
                    CatalogModelEntry(
                        alias="sonnet",
                        model="anthropic.claude-sonnet-4-5",
                        current=True,
                        description="Balanced coding model",
                    ),
                    CatalogModelEntry(
                        alias="haiku",
                        model="anthropic.claude-haiku-4-5",
                        current=True,
                        fast=True,
                        description="Fast lightweight model",
                    ),
                    CatalogModelEntry(
                        alias="sonnet-legacy",
                        model="anthropic.claude-3-5-sonnet-latest",
                        current=False,
                        description="Legacy Sonnet release",
                    ),
                ),
            ),
            ProviderOption(
                provider=Provider.RESPONSES,
                active=True,
                credential_label="api key",
                curated_entries=(
                    CatalogModelEntry(
                        alias="gpt5",
                        model="responses.gpt-5",
                        current=True,
                        description="OpenAI flagship model",
                    ),
                    CatalogModelEntry(
                        alias="codex",
                        model="responses.gpt-5-codex",
                        current=True,
                        description="Coding specialist",
                    ),
                ),
            ),
            ProviderOption(
                provider=Provider.COPILOT,
                active=copilot_active,
                credential_label="OAuth" if copilot_active else None,
                curated_entries=(
                    CatalogModelEntry(
                        alias="copilot-sonnet",
                        model="copilot.claude-sonnet-5",
                        current=True,
                        description="Copilot Claude Sonnet",
                    ),
                ),
            ),
            ProviderOption(
                provider=Provider.GOOGLE,
                active=False,
                disabled_reason="GEMINI_API_KEY not set",
                curated_entries=(
                    CatalogModelEntry(
                        alias="gemini",
                        model="google.gemini-2.5-pro",
                        current=True,
                        description="Google Gemini Pro",
                    ),
                ),
            ),
            ProviderOption(
                provider=Provider.GENERIC,
                active=True,
                credential_label="local",
                curated_entries=(),
                display_name="Generic (ollama)",
            ),
        ]
    )
    return ModelPickerSnapshot(providers=tuple(providers), config_payload={})


def _plain_lines(rendered: list[tuple[Any, bool]]) -> list[str]:
    return [line.plain.replace(CARET_SENTINEL, "") for line, _ in rendered]


def test_model_picker_state_is_toolkit_neutral() -> None:
    """model_picker_state.py must have zero Textual, prompt_toolkit, or ui.live imports."""
    path = Path("src/fast_agent/ui/model_picker_state.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    forbidden_prefixes = ("textual", "prompt_toolkit", "fast_agent.ui.live")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith(forbidden_prefixes), (
                    f"Forbidden import in model_picker_state.py: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert not node.module.startswith(forbidden_prefixes), (
                f"Forbidden from-import in model_picker_state.py: {node.module}"
            )


def test_controller_tabs_recent_overlays_local_and_glyphs() -> None:
    snapshot = _make_snapshot(copilot_active=False, include_overlays=True)
    controller = ModelPickerController(
        snapshot,
        recent_models=("anthropic.claude-sonnet-4-5", "responses.gpt-5"),
        default_model="anthropic.claude-sonnet-4-5",
    )

    assert controller.active_tab.key == "ready"
    assert [r.selected_value for r in controller.visible_rows() if r.is_recent] == [
        "anthropic.claude-sonnet-4-5",
        "responses.gpt-5",
    ]
    assert controller.select_tab("local")
    assert controller.active_tab.label == "My Models"
    selected = controller.selected_row()
    assert selected is not None and selected.selected_value == "local-qwen"

    by_key = {t.key: t for t in controller.tabs}
    assert by_key["anthropic"].glyph == "●"
    assert by_key["copilot"].glyph == "○"
    assert by_key["google"].glyph == "✗"


def test_typing_claude_keeps_the_current_provider_and_catalog() -> None:
    snapshot = _make_snapshot()
    controller = ModelPickerController(snapshot, initial_provider="responses")
    sheet = ModelPickerSheet(controller)

    assert controller.active_tab.key == "responses"
    assert controller.source == "curated"

    # Typing "claude" (starting with 'c') MUST filter, NOT toggle catalog source.
    step = sheet.handle(TextEvent("claude"))
    assert isinstance(step, SheetStep)
    assert not step.done
    assert controller.source == "curated"
    assert controller.query == "claude"
    # A filter cannot silently move a selection to a different provider.
    assert not controller.visible_rows()
    enter = sheet.handle(KeyEvent("enter"))
    assert enter is not None and not enter.done
    assert controller.select_tab("ready")
    assert any("claude-opus-4-6" in r.option.spec for r in controller.visible_rows())

    # First Esc clears the filter without closing the sheet.
    esc1 = sheet.handle(KeyEvent("escape"))
    assert isinstance(esc1, SheetStep)
    assert not esc1.done
    assert controller.query == ""

    # Second Esc closes the sheet with result=None.
    esc2 = sheet.handle(KeyEvent("escape"))
    assert isinstance(esc2, SheetStep)
    assert esc2.done is True
    assert esc2.result is None


def _astra_picker(initial: str) -> ModelPickerController:
    public = initial.startswith("responses.")
    route = Provider.RESPONSES if public else Provider.CODEX_RESPONSES
    provider = ProviderOption(
        provider=route,
        active=True,
        curated_entries=(
            CatalogModelEntry(
                alias="gpt63astra" if public else "astra",
                model=f"{route.config_name}.gpt-6.3-astra?reasoning={'medium' if public else 'high'}",
                current=True,
            ),
        ),
    )
    return ModelPickerController(
        ModelPickerSnapshot(providers=(provider,), config_payload={}),
        initial_model_spec=initial,
    )


@pytest.mark.parametrize(
    "route, billing", [("responses", "OpenAI API"), ("codexresponses", "Codex subscription")]
)
def test_live_picker_selects_persistent_and_explains_its_budget(route: str, billing: str) -> None:
    model = f"{route}.gpt-6.3-astra"
    sheet = ModelPickerSheet(_astra_picker(f"{model}?reasoning=max"))
    sheet.handle(KeyEvent("f6"))
    frame = sheet.frame()
    assert any(billing in line.plain for line in frame.preview)
    assert any("[persistent]" in line.plain for line in frame.preview)
    assert any("24h" in line.plain and "/stop" in line.plain for line in frame.preview)
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.result and step.result.resolved_model == f"{model}?reasoning=persistent"


@pytest.mark.asyncio
async def test_startup_context_toggle_changes_preview_and_selected_window() -> None:
    from fast_agent.llm.model_factory import ModelFactory

    app = StartupModelPickerApp(_astra_picker("astra"))
    async with app.run_test(size=(110, 22)) as pilot:
        frame = app.sheet.frame()
        assert any("272k · 872k available" in line.plain for line in frame.preview)
        assert any(h.key == "alt+c" for h in frame.hints)

        await pilot.press("alt+c")
        frame = app.sheet.frame()
        assert any("872k · long context on" in line.plain for line in frame.preview)
        assert frame.echo == "codexresponses.gpt-6.3-astra?reasoning=high&long_context=true"
        await pilot.press("enter")

    assert isinstance(app.return_value, ModelPickerOutcome)
    selected = app.return_value.resolved_model
    assert selected and frame.echo == selected
    assert ModelFactory.resolve_model_spec(selected).context_window == 872_000


@pytest.mark.parametrize("setting", ["long_context=true", "context=1m"])
def test_live_picker_reopens_long_context_and_switches_back(setting: str) -> None:
    model = "codexresponses.gpt-6.3-astra?reasoning=low"
    spec = f"{model}&{setting}"
    sheet = ModelPickerSheet(_astra_picker(spec))
    assert any("872k" in line.plain for line in sheet.frame().preview)
    assert sheet.frame().echo == spec
    sheet.handle(KeyEvent("alt_c"))
    assert any("272k" in line.plain for line in sheet.frame().preview)
    assert sheet.frame().echo == model
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.result and step.result.resolved_model == model


@pytest.mark.parametrize(
    ("spec", "window"),
    [("anthropic.claude-haiku-4-5", "200k"), ("astra?context_window=123000", "123k")],
)
def test_fixed_context_is_shown_without_toggle(spec: str, window: str) -> None:
    controller = (
        _astra_picker(spec)
        if spec.startswith("astra")
        else ModelPickerController(_make_snapshot(), initial_model_spec=spec)
    )
    sheet = ModelPickerSheet(controller)
    frame = sheet.frame()
    assert any(window in line.plain for line in frame.preview)
    assert not any(h.key == "alt+c" for h in frame.hints)
    sheet.handle(KeyEvent("alt_c"))
    assert sheet.frame().echo == frame.echo


def test_ctrl_l_and_alt_a_toggle_curated_vs_all() -> None:
    snapshot = _make_snapshot()
    controller = ModelPickerController(snapshot, initial_provider="anthropic")
    sheet = ModelPickerSheet(controller)

    curated_count = len(controller.visible_rows())
    assert controller.source == "curated"

    step1 = sheet.handle(KeyEvent("ctrl_l"))
    assert isinstance(step1, SheetStep)
    assert controller.source == "all"
    all_count = len(controller.visible_rows())
    assert all_count > curated_count

    step2 = sheet.handle(KeyEvent("alt_a"))
    assert isinstance(step2, SheetStep)
    assert controller.source == "curated"
    assert len(controller.visible_rows()) == curated_count


def test_apply_copilot_status_updates_without_blocking() -> None:
    snapshot = _make_snapshot(copilot_active=False)
    controller = ModelPickerController(snapshot, initial_provider="copilot")
    assert controller.active_tab.key == "copilot"
    assert controller.active_tab.glyph == "○"
    res_before = controller.selected_result()
    assert res_before is not None
    assert res_before.activation_action == ProviderActivation(Provider.COPILOT)

    changed = controller.apply_copilot_status(True, credential_label="OAuth")
    assert changed is True
    assert controller.active_tab.key == "copilot"
    assert controller.active_tab.glyph == "●"
    res_after = controller.selected_result()
    assert res_after is not None
    assert res_after.activation_action is None
    assert res_after.resolved_model == "copilot.claude-sonnet-5"


def test_exact_model_entry_corrects_the_provider_and_restores_filter() -> None:
    sheet = ModelPickerSheet(ModelPickerController(_make_snapshot()))
    sheet.handle(TextEvent("sonnet"))
    sheet.handle(KeyEvent("ctrl_g"))
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(TextEvent("anthrpic.claude-sonnet-4-5"))
    assert "Did you mean anthropic" in sheet.frame().status
    enter = sheet.handle(KeyEvent("enter"))
    assert enter is not None and not enter.done
    sheet.handle(KeyEvent("tab"))
    assert sheet.frame().echo == "anthropic.claude-sonnet-4-5"
    sheet.handle(KeyEvent("escape"))
    assert sheet.frame().query == "sonnet"


def test_run_live_model_selection_activation_loop() -> None:
    activated_providers: list[Provider] = []
    copilot_active = False
    opens = 0

    def _build_snap(**_kwargs: Any) -> ModelPickerSnapshot:
        return _make_snapshot(copilot_active=copilot_active)

    async def _activate(action: ProviderActivation) -> bool:
        nonlocal copilot_active
        activated_providers.append(action.provider)
        copilot_active = True
        return True

    async def _run_sheet(sheet: Any) -> ModelPickerOutcome | None:
        nonlocal opens
        opens += 1
        assert isinstance(sheet, ModelPickerSheet)
        if opens == 1:
            # First pass: select Copilot while unauthenticated -> triggers activation_action.
            assert sheet.controller.select_tab("copilot")
            step = sheet.handle(KeyEvent("enter"))
            assert step is not None and step.done
            return step.result
        # Signing in moves focus but is not itself a switch.
        assert sheet.controller.current_model_spec is None
        assert not sheet.controller.selected_row().is_current
        assert sheet.controller.active_tab.key == "copilot"
        assert sheet.controller.active_tab.glyph == "●"
        step = sheet.handle(KeyEvent("enter"))
        assert step is not None and step.done
        return step.result

    resolved = asyncio.run(
        run_live_model_selection(
            _run_sheet,
            initial_provider="anthropic",
            activate_provider_fn=_activate,
            snapshot_builder=_build_snap,
        )
    )
    assert activated_providers == [Provider.COPILOT]
    assert opens == 2
    assert resolved == "copilot.claude-sonnet-5"


def test_layout_frame_responsive_widths_and_invariants() -> None:
    snapshot = _make_snapshot(include_overlays=True)
    controller = ModelPickerController(
        snapshot,
        initial_provider="anthropic",
        initial_model_spec="anthropic.claude-sonnet-4-5",
        default_model="anthropic.claude-sonnet-4-5",
    )
    sheet = ModelPickerSheet(controller, agent_name="dev")

    for cols in (120, 72, 40):
        sheet.set_viewport(cols, 20)
        frame = sheet.frame()
        assert frame.tall
        assert all(row.folded is None for row in frame.rows)
        plain = _plain_lines(layout_frame(frame, cols=cols, max_rows=20, glyphs=UNICODE_GLYPHS))
        assert plain
        assert all(cell_len(line) <= cols for line in plain)
        assert "sonnet" in "\n".join(plain)
        assert all("▸" not in line and "▾" not in line for line in plain)

    sheet.handle(TextEvent("?"))
    detail = sheet.frame().detail
    assert detail is not None and "sonnet" in detail.title
    sheet.handle(KeyEvent("alt_down"))
    detail = sheet.frame().detail
    assert detail is not None and detail.scroll > 0
    sheet.handle(KeyEvent("alt_up"))
    detail = sheet.frame().detail
    assert detail is not None and detail.scroll == 0
    sheet.handle(KeyEvent("escape"))

    # Every mutating navigation / edit key returns SheetStep (never None).
    for ev in (
        KeyEvent("down"),
        KeyEvent("up"),
        KeyEvent("ctrl_n"),
        KeyEvent("ctrl_p"),
        KeyEvent("pagedown"),
        KeyEvent("pageup"),
        KeyEvent("page_down"),
        KeyEvent("page_up"),
        KeyEvent("end"),
        KeyEvent("home"),
        KeyEvent("right"),
        KeyEvent("left"),
        KeyEvent("tab"),
        KeyEvent("shift_tab"),
        PasteEvent("opus"),
        KeyEvent("backspace"),
        KeyEvent("ctrl_w"),
        TextEvent("sonnet"),
        KeyEvent("ctrl_u"),
    ):
        res = sheet.handle(ev)
        assert isinstance(res, SheetStep), f"Event {ev!r} returned {res!r} instead of SheetStep"


def test_real_snapshot_frame_performance_under_50ms() -> None:
    import time

    from fast_agent.ui.model_picker_common import build_snapshot

    snapshot = build_snapshot()
    controller = ModelPickerController(
        snapshot,
        initial_model_spec="responses.gpt-5",
        default_model="responses.gpt-5",
    )
    sheet = ModelPickerSheet(controller)

    t0 = time.perf_counter()
    f1 = sheet.frame()
    t1 = time.perf_counter()
    assert f1.rows
    assert (t1 - t0) * 1000 < 50.0, f"Initial frame too slow: {(t1 - t0) * 1000:.2f}ms"

    # Repeated frames and typing in curated mode must stay well under 50ms.
    controller.set_query("zzznomatch")
    t2 = time.perf_counter()
    _ = sheet.frame()
    _ = sheet.frame()
    t3 = time.perf_counter()
    assert (t3 - t2) * 1000 < 50.0, f"No-match frames too slow: {(t3 - t2) * 1000:.2f}ms"


def test_copilot_preflight_carry_over_and_query_preservation() -> None:
    preflight_calls = 0
    opens = 0

    def _build_snap(**_kwargs: Any) -> ModelPickerSnapshot:
        return _make_snapshot(copilot_active=False)

    async def _preflight(_payload: dict[str, object]) -> bool:
        nonlocal preflight_calls
        preflight_calls += 1
        return True

    async def _run_sheet(sheet: Any) -> ModelPickerOutcome | None:
        nonlocal opens
        opens += 1
        assert isinstance(sheet, ModelPickerSheet)
        redrawn = asyncio.Event()
        host = SheetHost(sheet, on_redraw=redrawn.set)
        await host.wait_for_effects()
        assert redrawn.is_set()
        assert sheet.controller.select_tab("copilot")
        assert sheet.controller.active_tab.glyph == "●"
        host.handle_event(KeyEvent("enter"))
        assert host.closed
        return await host.future

    resolved = asyncio.run(
        run_live_model_selection(
            _run_sheet,
            initial_provider="anthropic",
            snapshot_builder=_build_snap,
            copilot_preflight_fn=_preflight,
        )
    )
    assert preflight_calls == 1
    assert opens == 1
    assert resolved == "copilot.claude-sonnet-5"


def test_switch_during_a_turn_queues_the_choice_and_checks_unavailable_models() -> None:
    ctrl = ModelPickerController(_make_snapshot(), initial_provider="anthropic")
    sheet = ModelPickerSheet(ctrl, is_turn_active=lambda: True)
    frame = sheet.frame()
    assert "queued for next turn" in frame.summary
    assert any(h.key == "enter" and h.verb.startswith("queue") for h in frame.hints)
    assert frame.echo == "anthropic.claude-opus-4-6"

    # Inactive provider (Google) requires 2nd Enter confirmation.
    assert ctrl.select_tab("google")
    first_enter = sheet.handle(KeyEvent("enter"))
    assert first_enter is not None and not first_enter.done
    assert "press enter again" in sheet.frame().status
    second_enter = sheet.handle(KeyEvent("enter"))
    assert second_enter is not None and second_enter.done
    assert second_enter.result is not None
    assert second_enter.result.resolved_model == "google.gemini-2.5-pro"


@pytest.mark.asyncio
async def test_open_model_picker_shortcut_dispatches_slash_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    app = WorkbenchApp()
    dispatched: list[str] = []
    monkeypatch.setattr(app, "_enqueue_or_run", dispatched.append)
    async with app.run_test() as pilot:
        await pilot.press("ctrl+x", "m")
    assert dispatched == ["/models"]


@pytest.mark.asyncio
async def test_startup_picker_restores_legacy_model_and_selects_filtered_overlay() -> None:
    controller = ModelPickerController(
        _make_snapshot(copilot_active=True, include_overlays=True),
        initial_provider="anthropic",
        initial_model_spec="anthropic.claude-3-5-sonnet-latest",
    )
    app = StartupModelPickerApp(controller)
    async with app.run_test(size=(96, 21)) as pilot:
        frame = app.sheet.frame()
        assert "last used" in frame.summary
        assert frame.echo == "anthropic.claude-3-5-sonnet-latest"
        await pilot.press("tab", "q", "w")
        assert controller.active_tab.key == "overlays"
        assert controller.query == "qw"
        assert app.sheet.frame().echo == "local-qwen"
        await pilot.press("enter")

    assert isinstance(app.return_value, ModelPickerOutcome)
    assert app.return_value.resolved_model == "local-qwen"


def _last_session() -> StartupSession:
    return StartupSession("session-123", "Model picker improvements", datetime.now(UTC), "other")


@pytest.mark.asyncio
async def test_startup_resume_detail_copies_selected_text(monkeypatch: pytest.MonkeyPatch) -> None:
    copied: list[str] = []
    monkeypatch.setattr(
        "fast_agent.ui.live.startup_model_picker.copy_text_pure",
        lambda text, **_: copied.append(text) is None,
    )
    app = StartupModelPickerApp(_astra_picker("astra"), load_session=_last_session)
    async with app.run_test(size=(120, 30)) as pilot:
        await app.host.wait_for_effects()
        await pilot.press("home", "up")
        detail = app.picker.query_one(".wb-sheet-body")
        y = next(
            i
            for i, line in enumerate(app.screen._compositor.render_strips())
            if "Model picker improvements" in line.text and i >= app.picker.region.y
        )
        offset = y - detail.region.y
        await pilot.mouse_down(detail, offset=(2, offset))
        await pilot.hover(detail, offset=(13, offset))
        await pilot.mouse_up(detail, offset=(13, offset))
        await pilot.pause()
        assert copied == ["Model picker"]


@pytest.mark.asyncio
async def test_startup_resume_sits_above_last_used_without_stealing_enter() -> None:
    controller = ModelPickerController(
        _make_snapshot(copilot_active=True),
        initial_provider="anthropic",
        initial_model_spec="anthropic.claude-haiku-4-5",
        recent_models=("anthropic.claude-haiku-4-5",),
    )
    app = StartupModelPickerApp(controller, load_session=_last_session)
    async with app.run_test(size=(96, 21)) as pilot:
        await app.host.wait_for_effects()
        assert "Model picker improvements" in str(app.startup.render())
        assert app.sheet.frame().cursor == 0
        assert app.sheet.frame().echo == "anthropic.claude-haiku-4-5"
        await pilot.press("down")
        assert app.sheet.frame().echo == "anthropic.claude-opus-4-6"
        await pilot.press("up", "up")
        assert app.sheet.frame().cursor == -1
        assert app.sheet.frame().echo == "--resume session-123"
        await pilot.press("down")
        assert app.sheet.frame().cursor == 0
        await pilot.press("enter")

    assert isinstance(app.return_value, ModelPickerOutcome)
    assert app.return_value.resolved_model == "anthropic.claude-haiku-4-5"


@pytest.mark.asyncio
@pytest.mark.parametrize("keys", [("up", "enter"), ("down", "ctrl+r")])
async def test_startup_picker_returns_displayed_session(keys: tuple[str, ...]) -> None:
    controller = ModelPickerController(
        _make_snapshot(copilot_active=True), initial_provider="ready"
    )
    session = _last_session()
    app = StartupModelPickerApp(controller, load_session=lambda: session)
    async with app.run_test(size=(48, 12)) as pilot:
        await app.host.wait_for_effects()
        assert "Resume previous" in str(app.startup.render())
        await pilot.press(*keys)
    assert app.return_value == session


@pytest.mark.asyncio
async def test_startup_resume_returns_to_provider_and_filter_navigation() -> None:
    controller = ModelPickerController(
        _make_snapshot(copilot_active=True), initial_provider="ready"
    )
    app = StartupModelPickerApp(controller, load_session=_last_session)
    async with app.run_test() as pilot:
        await app.host.wait_for_effects()
        await pilot.press("up", "right")
        assert controller.active_tab.key == "overlays"
        await pilot.press("left", "up", "escape")
        assert controller.active_tab.key == "ready"
        assert app.sheet.frame().cursor == 0
        await pilot.press("up", "h", "a", "i", "up")
        assert controller.query == "hai"
        assert app.sheet.frame().echo == "anthropic.claude-haiku-4-5"
        await pilot.press("escape", "escape")
    assert app.return_value is None


@pytest.mark.asyncio
async def test_startup_picker_stays_at_bottom_on_resize() -> None:
    app = StartupModelPickerApp(ModelPickerController(_make_snapshot(copilot_active=True)))
    async with app.run_test(size=(160, 48)) as pilot:
        assert app.picker.region.bottom == 48
        assert app.picker.region.width == 160
        startup = app.query_one("#startup-screen")
        assert "Ctrl+x m" in str(startup.render())
        assert startup.region.bottom <= app.picker.region.y

        # A height-only resize need not resize the sheet widget itself.
        await pilot.resize_terminal(160, 12)
        await pilot.pause()
        assert app.picker.region.bottom == 12
        assert "fast-agent" in str(startup.render())
        assert "Ctrl+x m" not in str(startup.render())
        assert startup.region.bottom <= app.picker.region.y

        await pilot.resize_terminal(80, 24)
        await pilot.pause()
        assert app.picker.region.bottom == 24
        assert app.picker.region.width == 80
        assert "Ctrl+x m" in str(startup.render())


@pytest.mark.asyncio
async def test_mobile_picker_taps_focus_before_accepting() -> None:
    controller = ModelPickerController(
        _make_snapshot(copilot_active=True),
        initial_provider="anthropic",
        initial_model_spec="anthropic.claude-haiku-4-5",
        recent_models=("anthropic.claude-haiku-4-5",),
    )
    app = StartupModelPickerApp(controller, load_session=_last_session)
    async with app.run_test(size=(48, 18)) as pilot:
        await app.host.wait_for_effects()
        await pilot.pause()

        def target(label: str) -> tuple[int, int]:
            for y, strip in enumerate(app.screen._compositor.render_strips()):
                if label in strip.text:
                    return strip.text.index(label), y
            pytest.fail(f"{label!r} missing from mobile picker")

        assert app.sheet.frame().detail is None
        await pilot.click(offset=target("next"))
        assert controller.active_tab.key == "overlays"
        await pilot.click(offset=target("prev"))
        assert controller.active_tab.key == "ready"

        # The full width of the displayed row is tappable.
        _, y = target("opus")
        await pilot.click(offset=(44, y))
        assert app.sheet.frame().echo == "anthropic.claude-opus-4-6"
        assert not app.host.closed
        await pilot.click(offset=target("details"))
        assert app.sheet.frame().detail is not None
        await pilot.click(offset=target("hide"))
        assert app.sheet.frame().detail is None
        await pilot.click(offset=target("Resume"))
        assert app.sheet.resume_focused and not app.host.closed
        await pilot.click(offset=target("sonnet"))
        assert not app.sheet.resume_focused
        await pilot.click(offset=target("enter start"))

    assert isinstance(app.return_value, ModelPickerOutcome)
    assert app.return_value.resolved_model == "anthropic.claude-sonnet-4-5"


@pytest.mark.asyncio
async def test_mobile_picker_tapped_select_respects_inactive_confirmation() -> None:
    controller = ModelPickerController(
        _make_snapshot(copilot_active=True), initial_provider="google"
    )
    app = StartupModelPickerApp(controller)
    async with app.run_test(size=(48, 18)) as pilot:
        await pilot.click(offset=(42, 17))
        assert not app.host.closed
        assert "press enter again" in app.sheet.frame().status
        await pilot.click(offset=(42, 17))

    assert isinstance(app.return_value, ModelPickerOutcome)
    assert app.return_value.resolved_model == "google.gemini-2.5-pro"


@pytest.mark.asyncio
async def test_live_picker_height_resize_and_small_screen_detail() -> None:
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.workbench_app import WorkbenchApp

    controller = ModelPickerController(_make_snapshot(), initial_provider="anthropic")
    sheet = ModelPickerSheet(controller)
    app = WorkbenchApp(store=SessionActivityStore(), default_agent="dev")
    async with app.run_test(size=(72, 28)) as pilot:
        task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        assert sheet.frame().preview
        await pilot.resize_terminal(72, 18)
        await pilot.pause()
        assert sheet.frame().detail is None
        await pilot.resize_terminal(40, 16)
        await pilot.press("question_mark")
        assert sheet.frame().detail is not None
        assert not sheet.frame().rows
        await pilot.press("escape")
        assert sheet.frame().rows and sheet.frame().detail is None
        await pilot.resize_terminal(120, 28)
        await pilot.pause()
        assert sheet.frame().preview
        await pilot.press("escape")
        assert await asyncio.wait_for(task, timeout=2) is None


@pytest.mark.asyncio
async def test_startup_picker_narrow_escape_and_custom_entry() -> None:
    controller = ModelPickerController(_make_snapshot(copilot_active=True))
    app = StartupModelPickerApp(controller)
    async with app.run_test(size=(48, 12)) as pilot:
        await pilot.press("q", "escape")
        assert controller.query == ""
        await pilot.press("ctrl+g", *"generic.llama3")
        assert app.sheet.frame().echo == "generic.llama3"
        await pilot.press("enter")

    assert isinstance(app.return_value, ModelPickerOutcome)
    assert app.return_value.resolved_model == "generic.llama3"


@pytest.mark.asyncio
async def test_startup_picker_cancels_pending_auth_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def probe(payload: dict[str, object]) -> bool:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()
        return False

    monkeypatch.setattr("fast_agent.ui.model_picker.preflight_copilot_auth", probe)
    app = StartupModelPickerApp(ModelPickerController(_make_snapshot()))
    async with app.run_test() as pilot:
        await asyncio.wait_for(started.wait(), timeout=2)
        await pilot.press("escape")
        assert app.host.closed

    assert app.return_value is None
    assert stopped.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("navigate", [False, True])
async def test_startup_picker_accepts_input_while_keyring_is_blocked(
    monkeypatch: pytest.MonkeyPatch, navigate: bool
) -> None:
    started = threading.Event()
    release = threading.Event()

    def status() -> dict[str, object]:
        started.set()
        assert release.wait(timeout=5)
        return {"present": True, "expired": False, "source": "auth.json"}

    async def no_copilot(_payload: object) -> bool:
        return False

    monkeypatch.setattr("fast_agent.ui.model_picker.preflight_copilot_auth", no_copilot)
    monkeypatch.setattr("fast_agent.llm.provider.openai.codex_oauth.get_codex_token_status", status)
    monkeypatch.setattr("fast_agent.llm.provider.openai.xai_oauth.get_xai_token_status", lambda: {})
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    spec = "codexresponses.gpt-5.4?reasoning=high"
    controller = ModelPickerController.from_config(
        config_payload={},
        initial_provider="codexresponses",
        initial_model_spec=spec,
        defer_oauth=True,
    )
    assert not started.is_set()
    app = StartupModelPickerApp(controller)
    try:
        async with app.run_test(size=(96, 24)) as pilot:
            assert await asyncio.to_thread(started.wait, 2)
            assert "Checking" in (app.sheet.frame().echo or "")
            await pilot.press("enter")
            assert not app.host.closed
            if navigate:
                await pilot.press("down")
                selected = controller.selected_row()
                assert selected is not None
            release.set()
            await app.host.wait_for_effects()
            if navigate:
                assert not app.host.closed
                current = controller.selected_row()
                assert current is not None and current.option.spec == selected.option.spec
                await pilot.press("escape")
    finally:
        release.set()
    if not navigate:
        assert isinstance(app.return_value, ModelPickerOutcome)
        assert app.return_value.resolved_model == spec
        assert app.return_value.activation_action is None


def test_startup_xai_api_key_does_not_skip_fast_oauth_or_block_on_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui.model_picker_common import ProviderCredentialSummary

    def no_keyring() -> None:
        pytest.fail("rendering or filtering the picker must not query OAuth")

    monkeypatch.setattr("fast_agent.llm.provider.openai.xai_oauth.get_xai_token_status", no_keyring)
    controller = ModelPickerController.from_config(
        config_payload={"xai": {"api_key": "test"}}, initial_provider="xai", defer_oauth=True
    )
    rows = controller.visible_rows()
    ordinary = next(r for r in rows if r.option.spec == "xai.grok-4.7")
    assert not ordinary.credential_pending
    assert ordinary.option.activation_action is None
    fast = next(r for r in rows if r.option.spec == "xai.grok-4.7-build-fast")
    assert fast.credential_pending
    controller.set_cursor(rows.index(fast))
    controller.apply_oauth_status(Provider.XAI, ProviderCredentialSummary(False))
    selected = controller.selected_row()
    assert selected is not None and not selected.credential_pending
    assert selected.option.activation_action == ProviderActivation(Provider.XAI)
