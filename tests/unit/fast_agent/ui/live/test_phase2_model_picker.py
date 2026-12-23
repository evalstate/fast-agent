"""Contract and layout tests for Phase 2B: ModelPickerController & ModelPickerSheet."""

from __future__ import annotations

import ast
import asyncio
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from rich.cells import cell_len

from fast_agent.llm import model_overlays
from fast_agent.llm.model_overlays import load_model_overlay_registry
from fast_agent.llm.model_selection import CatalogModelEntry
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_picker_sheet import (
    LlamaCppProbeResult,
    ModelPickerOutcome,
    ModelPickerSheet,
    persist_llamacpp_overlay,
    run_live_model_selection,
)
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    KeyEvent,
    PasteEvent,
    SheetStep,
    TextEvent,
    layout_frame,
)
from fast_agent.ui.live.startup_model_picker import StartupModelPickerApp
from fast_agent.ui.live.styles import UNICODE_GLYPHS
from fast_agent.ui.model_picker_common import (
    GENERIC_CUSTOM_MODEL_SENTINEL,
    LLAMACPP_IMPORT_SENTINEL,
    LLAMACPP_PROVIDER_KEY,
    ModelPickerSnapshot,
    ProviderActivation,
    ProviderOption,
)
from fast_agent.ui.model_picker_state import (
    LOCAL_TAB_KEY,
    OVERLAYS_TAB_KEY,
    RECENT_TAB_KEY,
    LocalLlamaCppModel,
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
                provider=None,
                active=False,
                curated_entries=(),
                key=LLAMACPP_PROVIDER_KEY,
                display_name="llama.cpp",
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

    tab_keys = [t.key for t in controller.tabs]
    assert tab_keys[0] == RECENT_TAB_KEY
    assert OVERLAYS_TAB_KEY in tab_keys
    assert LOCAL_TAB_KEY in tab_keys
    # llamacpp and generic are grouped into the local tab
    assert LLAMACPP_PROVIDER_KEY not in tab_keys
    assert Provider.GENERIC.config_name not in tab_keys

    by_key = {t.key: t for t in controller.tabs}
    assert by_key["anthropic"].glyph == "●"
    assert by_key["copilot"].glyph == "○"
    assert by_key["google"].glyph == "✗"

    # Switching to local tab exposes both llama.cpp import and generic custom sentinels.
    assert controller.select_tab(LOCAL_TAB_KEY)
    local_specs = {r.option.spec for r in controller.visible_rows()}
    assert LLAMACPP_IMPORT_SENTINEL in local_specs
    assert GENERIC_CUSTOM_MODEL_SENTINEL in local_specs

    # Recent tab exposes recent models.
    assert controller.select_tab(RECENT_TAB_KEY)
    recent_specs = [r.option.spec for r in controller.visible_rows()]
    assert recent_specs == ["anthropic.claude-sonnet-4-5", "responses.gpt-5"]


def test_controller_typing_claude_filters_without_toggling_catalog_and_auto_widens() -> None:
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
    # Active tab is 'responses' (0 claude matches), so smart auto-widen engages!
    rows = controller.visible_rows()
    assert controller.widened_all_providers is True
    assert any("claude-opus-4-6" in r.option.spec for r in rows)

    # First Esc clears the filter without closing the sheet.
    esc1 = sheet.handle(KeyEvent("escape"))
    assert isinstance(esc1, SheetStep)
    assert not esc1.done
    assert controller.query == ""
    assert controller.widened_all_providers is False

    # Second Esc closes the sheet with result=None.
    esc2 = sheet.handle(KeyEvent("escape"))
    assert isinstance(esc2, SheetStep)
    assert esc2.done is True
    assert esc2.result is None


def _astra_picker(initial: str) -> ModelPickerController:
    codex = ProviderOption(
        provider=Provider.CODEX_RESPONSES,
        active=True,
        curated_entries=(
            CatalogModelEntry(
                alias="astra",
                model="codexresponses.gpt-6.3-astra?reasoning=high",
                current=True,
            ),
        ),
    )
    return ModelPickerController(
        ModelPickerSnapshot(providers=(codex,), config_payload={}),
        initial_model_spec=initial,
    )


@pytest.mark.asyncio
async def test_startup_context_toggle_changes_preview_and_selected_window() -> None:
    from fast_agent.llm.model_factory import ModelFactory

    app = StartupModelPickerApp(_astra_picker("astra"))
    async with app.run_test(size=(110, 22)) as pilot:
        frame = app.sheet.frame()
        assert frame.rows[0].trail.startswith("272k")
        assert frame.detail is not None
        assert any("272k · 872k available" in line.plain for line in frame.detail.lines)
        assert any(h.key == "alt+c" for h in frame.hints)

        await pilot.press("alt+c")
        frame = app.sheet.frame()
        assert frame.rows[0].trail.startswith("872k")
        assert frame.detail is not None
        assert any("872k · long context on" in line.plain for line in frame.detail.lines)
        assert frame.echo == "--model codexresponses.gpt-6.3-astra?reasoning=high&long_context=true"
        await pilot.press("enter")

    assert isinstance(app.return_value, ModelPickerOutcome)
    selected = app.return_value.resolved_model
    assert selected and frame.echo == f"--model {selected}"
    assert ModelFactory.resolve_model_spec(selected).context_window == 872_000


@pytest.mark.parametrize("setting", ["long_context=true", "context=1m"])
def test_live_picker_reopens_long_context_and_switches_back(setting: str) -> None:
    spec = f"astra?reasoning=low&{setting}"
    sheet = ModelPickerSheet(_astra_picker(spec), show_detail=False)
    assert sheet.frame().rows[0].trail.startswith("872k")
    assert sheet.frame().echo == f"/model switch {spec}"
    sheet.handle(KeyEvent("alt_c"))
    assert sheet.frame().rows[0].trail.startswith("272k")
    assert sheet.frame().echo == "/model switch astra?reasoning=low"
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.result and step.result.resolved_model == "astra?reasoning=low"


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
    assert frame.rows[frame.cursor].trail.startswith(window)
    assert not any(h.key == "alt+c" for h in frame.hints)
    sheet.handle(KeyEvent("alt_c"))
    assert sheet.frame().echo == f"/model switch {spec}"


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


def test_inline_custom_model_sub_mode() -> None:
    snapshot = _make_snapshot()
    controller = ModelPickerController(snapshot, initial_provider="generic")
    sheet = ModelPickerSheet(controller)

    # Locate the generic custom model row on the local tab and press Enter.
    rows = controller.visible_rows()
    generic_idx = next(
        i for i, r in enumerate(rows) if r.option.spec == GENERIC_CUSTOM_MODEL_SENTINEL
    )
    controller.set_cursor(generic_idx)

    step = sheet.handle(KeyEvent("enter"))
    assert isinstance(step, SheetStep)
    assert not step.done
    assert sheet.mode == "custom_spec"

    # Esc returns to browse mode without closing.
    back = sheet.handle(KeyEvent("escape"))
    assert isinstance(back, SheetStep)
    assert not back.done
    assert sheet.mode == "browse"

    # Ctrl+G also enters custom spec mode directly.
    step_g = sheet.handle(KeyEvent("ctrl_g"))
    assert isinstance(step_g, SheetStep)
    assert sheet.mode == "custom_spec"

    step_type = sheet.handle(TextEvent("llama3.2"))
    assert isinstance(step_type, SheetStep)
    done_step = sheet.handle(KeyEvent("enter"))
    assert isinstance(done_step, SheetStep)
    assert done_step.done is True
    assert isinstance(done_step.result, ModelPickerOutcome)
    assert done_step.result.resolved_model == "generic.llama3.2"


@pytest.mark.asyncio
async def test_llamacpp_picker_persists_a_distinct_alias_for_a_session_only_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(model_overlays, "_EPHEMERAL_MODEL_OVERLAYS", {})
    model = LocalLlamaCppModel(
        model_id="vision", spec="openresponses.vision", server_url="http://example.test"
    )
    temporary = model_overlays.LoadedModelOverlay(
        model_overlays.ModelOverlayManifest(
            name="llamacpp-vision",
            provider=Provider.OPENRESPONSES,
            model=model.model_id,
            connection=model_overlays.ModelOverlayConnection(base_url="http://example.test/v1"),
        ),
        Path("<local>"),
    )
    model_overlays.register_ephemeral_model_overlay(temporary)
    name = await persist_llamacpp_overlay(model, start_path=tmp_path)
    assert name != temporary.name
    assert await persist_llamacpp_overlay(model, start_path=tmp_path) == name

    model_overlays.clear_ephemeral_model_overlays()
    saved = load_model_overlay_registry(start_path=tmp_path).by_name()[name]
    assert saved.manifest_path.is_file()
    assert saved.model_name == model.model_id


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["llamacpp-vision", "my-vision"])
async def test_llamacpp_picker_reuses_saved_overlay_without_rewriting_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "model-overlays" / f"{name}.yaml"
    path.parent.mkdir()
    original = f"""# Keep this local configuration.
name: {name}
provider: openresponses
model: vision
connection:
  base_url: http://example.test/v1/
  auth: env
  api_key_env: MY_VISION_TOKEN
  default_headers:
    X-Deployment: private
  max_prompt_images: null
defaults:
  temperature: 0.4
metadata:
  context_window: 8192
picker:
  label: Custom vision
"""
    path.write_text(original, encoding="utf-8")
    model = LocalLlamaCppModel(
        model_id="vision",
        spec="openresponses.vision",
        server_url="http://example.test",
        runtime_context_window=16384,
    )
    assert await persist_llamacpp_overlay(model, start_path=tmp_path) == name
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [3, "auto", None, "omitted"])
async def test_llamacpp_picker_reimport_preserves_prompt_image_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, limit: int | str | None
) -> None:
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path))
    model = LocalLlamaCppModel(
        model_id="vision", spec="openresponses.vision", server_url="http://example.test"
    )
    name = await persist_llamacpp_overlay(model, start_path=tmp_path)
    path = load_model_overlay_registry(start_path=tmp_path).by_name()[name].manifest_path
    manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "max_prompt_images" not in manifest["connection"]
    if limit != "omitted":
        manifest["connection"]["max_prompt_images"] = limit
        path.write_text(yaml.safe_dump(manifest), encoding="utf-8")

    assert await persist_llamacpp_overlay(model, start_path=tmp_path) == name
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["connection"].get("max_prompt_images", "omitted") == limit

    if limit == 3:
        other = LocalLlamaCppModel(
            model_id="other/vision", spec="openresponses.other/vision", server_url=model.server_url
        )
        other_name = await persist_llamacpp_overlay(other, start_path=tmp_path)
        assert other_name != name
        registry = load_model_overlay_registry(start_path=tmp_path)
        other_path = registry.by_name()[other_name].manifest_path
        other_saved = yaml.safe_load(other_path.read_text(encoding="utf-8"))
        assert "max_prompt_images" not in other_saved["connection"]


def test_inline_llamacpp_discovery_sub_mode_resolves_real_overlay(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    from fast_agent.llm.model_factory import ModelFactory

    monkeypatch.chdir(tmp_path)

    async def _fake_probe(url: str | None) -> LlamaCppProbeResult:
        return LlamaCppProbeResult(
            models=(
                LocalLlamaCppModel(
                    model_id="qwen3-coder-30b-a3b-q4",
                    spec="openresponses.qwen3-coder-30b-a3b-q4",
                    status="loaded",
                    runtime_context_window=32768,
                    training_context_window=262144,
                    server_url=url or "http://127.0.0.1:8080",
                    router_mode=True,
                ),
                LocalLlamaCppModel(
                    model_id="gemma-3-27b-it-q5",
                    spec="openresponses.gemma-3-27b-it-q5",
                    status="idle",
                    server_url=url or "http://127.0.0.1:8080",
                ),
            ),
            server_url=url or "http://127.0.0.1:8080",
            router_mode=True,
        )

    snapshot = _make_snapshot()
    controller = ModelPickerController(
        snapshot,
        start_path=tmp_path,
        initial_provider="llamacpp",
    )
    sheet = ModelPickerSheet(controller, llamacpp_probe_fn=_fake_probe)
    finished: list[ModelPickerOutcome | None] = []
    sheet.set_finish_callback(finished.append)

    rows = controller.visible_rows()
    llama_idx = next(i for i, r in enumerate(rows) if r.option.spec == LLAMACPP_IMPORT_SENTINEL)
    controller.set_cursor(llama_idx)

    # Selecting LLAMACPP_IMPORT_SENTINEL enters llamacpp sub-mode with an async effect.
    step = sheet.handle(KeyEvent("enter"))
    assert isinstance(step, SheetStep)
    assert not step.done
    assert sheet.mode == "llamacpp"
    assert step.effect is not None

    probe_effect = step.effect

    async def _run_probe() -> None:
        await probe_effect()

    asyncio.run(_run_probe())

    frame = sheet.frame()
    assert frame.tall is True
    assert len(frame.rows) == 2
    assert all(r.folded is None for r in frame.rows)
    assert frame.rows[0].label == "qwen3-coder-30b-a3b-q4"

    # Pressing Enter persists a real runnable overlay via an async effect and finishes.
    confirm = sheet.handle(KeyEvent("enter"))
    assert isinstance(confirm, SheetStep)
    assert confirm.effect is not None
    persist_effect = confirm.effect

    async def _run_persist() -> None:
        await persist_effect()

    asyncio.run(_run_persist())

    assert len(finished) == 1
    outcome = finished[0]
    assert isinstance(outcome, ModelPickerOutcome)
    assert outcome.resolved_model is not None
    assert not outcome.resolved_model.startswith("llamacpp.")

    # Verify the returned overlay alias resolves via real ModelFactory without ModelConfigError!
    resolved = ModelFactory.resolve_model_spec(outcome.resolved_model)
    assert resolved.model_config.provider == Provider.OPENRESPONSES
    assert resolved.model_config.model_name == "qwen3-coder-30b-a3b-q4"

    # Manual model ID (no server_url) also resolves via ModelFactory without ModelConfigError!
    sheet._llamacpp_models = ()
    sheet._llamacpp_query = "my-instruct-model"
    manual_confirm = sheet.handle(KeyEvent("enter"))
    assert isinstance(manual_confirm, SheetStep)
    assert manual_confirm.done is True
    assert isinstance(manual_confirm.result, ModelPickerOutcome)
    assert manual_confirm.result.resolved_model == "openresponses.my-instruct-model"
    manual_resolved = ModelFactory.resolve_model_spec(manual_confirm.result.resolved_model)
    assert manual_resolved.model_config.provider == Provider.OPENRESPONSES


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

    frame = sheet.frame()
    assert frame.tall is True
    assert frame.detail is not None
    assert all(row.folded is None for row in frame.rows)

    for cols in (120, 72, 40):
        rendered = layout_frame(frame, cols=cols, max_rows=20, glyphs=UNICODE_GLYPHS)
        plain = _plain_lines(rendered)
        assert plain, f"Empty layout at {cols} cols"
        for line in plain:
            assert cell_len(line) <= cols, f"Line overflow at {cols} cols: {line!r}"
            # Zero fold triangles on leaf model rows.
            assert "▸" not in line and "▾" not in line

        if cols == 120:
            # Split detail pane renders vertical gutter.
            assert any(" │ " in line for line in plain)
        if cols == 72:
            # Narrow drawer shows detail section without split gutter.
            assert not any(" │ " in line for line in plain)
            assert any("spec" in line for line in plain)

    # '?' toggles detail pane off and back on; alt_up/alt_down scroll detail.
    s_toggle = sheet.handle(TextEvent("?"))
    assert isinstance(s_toggle, SheetStep)
    assert sheet.frame().detail is None

    s_toggle2 = sheet.handle(TextEvent("?"))
    assert isinstance(s_toggle2, SheetStep)
    assert sheet.frame().detail is not None

    s_down = sheet.handle(KeyEvent("alt_down"))
    assert isinstance(s_down, SheetStep)
    detail_after_down = sheet.frame().detail
    assert detail_after_down is not None and detail_after_down.scroll == 3

    s_up = sheet.handle(KeyEvent("alt_up"))
    assert isinstance(s_up, SheetStep)
    detail_after_up = sheet.frame().detail
    assert detail_after_up is not None and detail_after_up.scroll == 0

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
        # Yield to let the background preflight task complete.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert sheet.controller.select_tab("copilot")
        # Preflight updated Copilot to active so Enter resolves directly without activation loop!
        assert sheet.controller.active_tab.glyph == "●"
        step = sheet.handle(KeyEvent("enter"))
        assert step is not None and step.done
        return step.result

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


def test_llamacpp_probe_generation_ignores_stale_probe() -> None:
    gate = asyncio.Event()
    calls = 0

    async def _probe(url: str | None) -> LlamaCppProbeResult:
        nonlocal calls
        calls += 1
        call_num = calls
        if call_num == 1:
            await gate.wait()
            return LlamaCppProbeResult(
                models=(
                    LocalLlamaCppModel(
                        model_id="stale-model",
                        spec="openresponses.stale-model",
                        server_url="http://127.0.0.1:8080",
                    ),
                ),
                server_url="http://127.0.0.1:8080",
            )
        return LlamaCppProbeResult(
            models=(
                LocalLlamaCppModel(
                    model_id="fresh-model",
                    spec="openresponses.fresh-model",
                    server_url="http://127.0.0.1:9090",
                ),
            ),
            server_url="http://127.0.0.1:9090",
        )

    async def _run() -> None:
        sheet = ModelPickerSheet(
            ModelPickerController(_make_snapshot(), initial_provider="llamacpp"),
            llamacpp_probe_fn=_probe,
        )
        sheet._mode = "llamacpp"
        s1 = sheet._trigger_llamacpp_probe(url="http://127.0.0.1:8080")
        s2 = sheet._trigger_llamacpp_probe(url="http://127.0.0.1:9090")
        assert s1.effect is not None and s2.effect is not None
        eff1 = s1.effect

        async def _run_first() -> None:
            await eff1()

        t1 = asyncio.create_task(_run_first())
        await asyncio.sleep(0)
        await s2.effect()
        gate.set()
        await t1
        assert [m.model_id for m in sheet._llamacpp_models] == ["fresh-model"]

    asyncio.run(_run())


def test_model_picker_ux_polish_mid_turn_auth_hints_confirmations_and_recent() -> None:
    # Recent tab is preferred when recent_models is non-empty and no current/provider override.
    snap = _make_snapshot(include_overlays=True)
    ctrl_recent = ModelPickerController(
        snap,
        recent_models=("anthropic.claude-sonnet-4-5",),
    )
    assert ctrl_recent.active_tab.key == RECENT_TAB_KEY

    # Mid-turn active shows queue hint & summary/echo; detail auth does not repeat "ready · ready".
    ctrl = ModelPickerController(snap, initial_provider="anthropic")
    sheet = ModelPickerSheet(ctrl, is_turn_active=lambda: True)
    frame = sheet.frame()
    from fast_agent.ui.sheet_hints import format_hints_plain

    assert "⧗ queued for next turn" in frame.summary
    assert "enter queue for next turn" in format_hints_plain(frame.hints)
    assert frame.echo is not None and "⧗ queued for next turn" in frame.echo
    assert frame.detail is not None
    # Detail title uses alias/label instead of repeating spec.
    assert frame.detail.title == "opus"

    # Footer never includes a tab-switch hint; wide tab strip carries the ⇥ tab cue.
    rendered_72 = layout_frame(frame, cols=72, max_rows=20, glyphs=UNICODE_GLYPHS)
    plain_72 = _plain_lines(rendered_72)
    assert all("provider" not in line for line in plain_72[-1:])
    rendered_120 = layout_frame(frame, cols=120, max_rows=20, glyphs=UNICODE_GLYPHS)
    assert any("⇥ tab" in line for line in _plain_lines(rendered_120))

    # Inactive provider (Google) requires 2nd Enter confirmation.
    assert ctrl.select_tab("google")
    first_enter = sheet.handle(KeyEvent("enter"))
    assert first_enter is not None and not first_enter.done
    assert "press enter again" in sheet.frame().status
    second_enter = sheet.handle(KeyEvent("enter"))
    assert second_enter is not None and second_enter.done
    assert second_enter.result is not None
    assert second_enter.result.resolved_model == "google.gemini-2.5-pro"

    # Custom spec with unknown provider requires 2nd Enter confirmation.
    sheet._enter_custom_spec_mode(initial_text="anthrpic.claude-sonnet-4-5")
    c1 = sheet.handle(KeyEvent("enter"))
    assert c1 is not None and not c1.done
    assert "unknown provider" in sheet.frame().status
    c2 = sheet.handle(KeyEvent("enter"))
    assert c2 is not None and c2.done


def test_model_picker_shared_chrome_hints_custom_tab_fix_and_llamacpp_plural() -> None:
    from fast_agent.ui.sheet_hints import format_hints_plain
    from fast_agent.ui.sheet_primitives import SheetHint

    snap = _make_snapshot()
    ctrl = ModelPickerController(snap, initial_provider="anthropic")
    sheet = ModelPickerSheet(ctrl)

    # Browse: structured hints, no ctrl+c, no tab-switch hint, esc close -> esc clear
    f0 = sheet.frame()
    assert isinstance(f0.hints, tuple) and all(isinstance(h, SheetHint) for h in f0.hints)
    plain0 = format_hints_plain(f0.hints)
    assert "ctrl+c" not in plain0
    assert "tab" not in plain0
    assert plain0.endswith("esc close")

    sheet.handle(TextEvent("claude"))
    assert format_hints_plain(sheet.frame().hints).endswith("esc clear")
    # ←/→ still switch tabs with a non-empty filter query
    first_tab = ctrl.active_tab.key
    sheet.handle(KeyEvent("right"))
    assert ctrl.active_tab.key != first_tab
    sheet.handle(KeyEvent("left"))
    assert ctrl.active_tab.key == first_tab

    # Custom-spec mode: tab fix is hinted only when a typo suggestion exists
    sheet._enter_custom_spec_mode(initial_text="anthropic.claude-sonnet-4-5")
    assert "tab fix" not in format_hints_plain(sheet.frame().hints)
    assert format_hints_plain(sheet.frame().hints).endswith("esc back")

    sheet._enter_custom_spec_mode(initial_text="anthrpic.claude-sonnet-4-5")
    assert "tab fix" in format_hints_plain(sheet.frame().hints)
    sheet.handle(KeyEvent("tab"))
    assert sheet.frame().input_value == (
        "anthropic.claude-sonnet-4-5",
        len("anthropic.claude-sonnet-4-5"),
    )
    assert "tab fix" not in format_hints_plain(sheet.frame().hints)

    # llama.cpp sub-mode: singular "1 model" vs plural "2 models", truthful esc clear vs back
    sheet._mode = "llamacpp"
    sheet._llamacpp_models = (
        LocalLlamaCppModel(model_id="qwen3", spec="openresponses.qwen3", status="loaded"),
    )
    f_one = sheet.frame()
    assert f_one.summary.startswith("1 model ·")
    assert format_hints_plain(f_one.hints).endswith("esc back")
    sheet.handle(TextEvent("q"))
    assert format_hints_plain(sheet.frame().hints).endswith("esc clear")
    sheet._llamacpp_models = (
        LocalLlamaCppModel(model_id="qwen3", spec="openresponses.qwen3", status="loaded"),
        LocalLlamaCppModel(model_id="llama3", spec="openresponses.llama3", status="loaded"),
    )
    assert sheet.frame().summary.startswith("2 models ·")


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
        assert frame.echo == "--model anthropic.claude-3-5-sonnet-latest"
        await pilot.press("shift+tab", "q", "w")
        assert controller.active_tab.key == "overlays"
        assert controller.query == "qw"
        assert app.sheet.frame().echo == "--model local-qwen"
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
        await app.workers.wait_for_complete()
        await pilot.press("home", "up")
        detail = app.picker.query_one(".wb-sheet-detail")
        await pilot.mouse_down(detail, offset=(0, 0))
        await pilot.hover(detail, offset=(11, 0))
        await pilot.mouse_up(detail, offset=(11, 0))
        await pilot.pause()
        assert copied == ["Model picker"]


@pytest.mark.asyncio
async def test_startup_resume_sits_above_last_used_without_stealing_enter() -> None:
    controller = ModelPickerController(
        _make_snapshot(copilot_active=True),
        initial_provider="anthropic",
        initial_model_spec="anthropic.claude-haiku-4-5",
    )
    app = StartupModelPickerApp(controller, load_session=_last_session)
    async with app.run_test(size=(96, 21)) as pilot:
        await app.workers.wait_for_complete()
        assert "Model picker improvements" in str(app.startup.render())
        assert app.sheet.frame().cursor == 0
        assert app.sheet.frame().echo == "--model anthropic.claude-haiku-4-5"
        await pilot.press("down")
        assert app.sheet.frame().echo == "--model anthropic.claude-opus-4-6"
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
        _make_snapshot(copilot_active=True), initial_provider="anthropic"
    )
    session = _last_session()
    app = StartupModelPickerApp(controller, load_session=lambda: session)
    async with app.run_test(size=(48, 12)) as pilot:
        await app.workers.wait_for_complete()
        assert "Ctrl+R" in str(app.startup.render())
        await pilot.press(*keys)
    assert app.return_value == session


@pytest.mark.asyncio
async def test_startup_resume_returns_to_provider_and_filter_navigation() -> None:
    controller = ModelPickerController(
        _make_snapshot(copilot_active=True), initial_provider="anthropic"
    )
    app = StartupModelPickerApp(controller, load_session=_last_session)
    async with app.run_test() as pilot:
        await app.workers.wait_for_complete()
        await pilot.press("up", "right")
        assert controller.active_tab.key != "anthropic"
        await pilot.press("left", "up", "escape")
        assert controller.active_tab.key == "anthropic"
        assert app.sheet.frame().cursor == 0
        await pilot.press("up", "h", "a", "i", "up")
        assert controller.query == "hai"
        assert app.sheet.frame().echo == "--model anthropic.claude-haiku-4-5"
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
    )
    app = StartupModelPickerApp(controller, load_session=_last_session)
    async with app.run_test(size=(48, 18)) as pilot:
        await app.workers.wait_for_complete()
        await pilot.pause()

        def target(label: str) -> tuple[int, int]:
            for y, strip in enumerate(app.screen._compositor.render_strips()):
                if label in strip.text:
                    return strip.text.index(label), y
            pytest.fail(f"{label!r} missing from mobile picker")

        assert app.sheet.frame().detail is None
        await pilot.click(offset=target("next"))
        assert controller.active_tab.key != "anthropic"
        await pilot.click(offset=target("prev"))
        assert controller.active_tab.key == "anthropic"

        # The empty space to the right of a model's second line is also tappable.
        _, y = target("anthropic.claude-opus")
        await pilot.click(offset=(44, y))
        assert app.sheet.frame().echo == "--model anthropic.claude-opus-4-6"
        assert not app.host.closed
        await pilot.click(offset=target("? detail"))
        assert app.sheet.frame().detail is not None
        await pilot.click(offset=target("? list"))
        assert app.sheet.frame().detail is None
        await pilot.click(offset=target("Resume"))
        assert app.sheet.resume_focused and not app.host.closed
        await pilot.click(offset=target("sonnet"))
        assert not app.sheet.resume_focused
        await pilot.click(offset=target("enter select"))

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
        assert sheet.frame().detail is not None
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
        assert sheet.frame().detail is not None
        await pilot.press("escape")
        assert await asyncio.wait_for(task, timeout=2) is None


@pytest.mark.asyncio
async def test_startup_picker_narrow_escape_and_custom_entry() -> None:
    controller = ModelPickerController(_make_snapshot(copilot_active=True))
    app = StartupModelPickerApp(controller)
    async with app.run_test(size=(48, 12)) as pilot:
        await pilot.press("q", "escape")
        assert controller.query == ""
        await pilot.press("ctrl+g", "l", "l", "a", "m", "a", "3")
        assert app.sheet.frame().echo == "--model generic.llama3"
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

    monkeypatch.setattr("fast_agent.ui.live.startup_model_picker._preflight_copilot_auth", probe)
    app = StartupModelPickerApp(ModelPickerController(_make_snapshot()))
    async with app.run_test() as pilot:
        await asyncio.wait_for(started.wait(), timeout=2)
        await pilot.press("escape")
        assert app.host.closed

    assert app.return_value is None
    assert stopped.is_set()


@pytest.mark.parametrize("provider", ["generic", LLAMACPP_PROVIDER_KEY])
def test_startup_local_rows_defer_to_cli_followup(provider: str) -> None:
    controller = ModelPickerController(_make_snapshot(), initial_provider=provider)
    sheet = ModelPickerSheet(controller, startup=True)
    controller.set_cursor(
        next(i for i, row in enumerate(controller.visible_rows()) if row.provider_key == provider)
    )
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.done and step.result is not None
    assert step.result.provider == provider
    assert step.result.resolved_model is None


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

    monkeypatch.setattr(
        "fast_agent.ui.live.startup_model_picker._preflight_copilot_auth", no_copilot
    )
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
            await app.workers.wait_for_complete()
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
