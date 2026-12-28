"""Behavior and layout tests for live TUI ``/image-gen`` command and ``ImageGenSheet``."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from prompt_toolkit.completion import CompleteEvent
from prompt_toolkit.document import Document
from rich.cells import cell_len

from fast_agent.core.exceptions import AgentConfigError, ProviderKeyError
from fast_agent.tools.image_gen import (
    IMAGE_GEN_AUTO_SPEC,
    KNOWN_IMAGE_GEN_MODELS,
    ImageGenModelOption,
    ResolvedImageGenModel,
    resolve_image_gen_model,
)
from fast_agent.ui.command_payloads import ImageGenCommand, is_command_payload
from fast_agent.ui.live.command_io import (
    LIVE_EXTRA_COMMANDS,
    LiveCommandIO,
    dispatch_live_slash_command,
)
from fast_agent.ui.live.image_gen_sheet import (
    ImageGenSheet,
    ImageGenSheetResult,
)
from fast_agent.ui.live.model import SessionActivityStore
from fast_agent.ui.live.picker_sheets import ToolCapabilitySheet
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.sheet_host import (
    CARET_SENTINEL,
    KeyEvent,
    TextEvent,
    layout_frame,
)
from fast_agent.ui.live.sheets import WorkbenchSheetWidget
from fast_agent.ui.live.slash_policy import classify_live_slash_input
from fast_agent.ui.live.stream_renderer import render_text_ansi16
from fast_agent.ui.live.styles import resolve_glyph_set
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.prompt.completer import AgentCompleter
from fast_agent.ui.prompt.completion_adapter import derive_ghost_hint
from fast_agent.ui.prompt.parser import parse_special_input
from fast_agent.ui.prompt.turn_input_commands import is_concurrent_safe_command
from fast_agent.ui.sheet_hints import format_hints_plain
from fast_agent.ui.tool_capabilities import ToolCapabilityModel, ToolEntry, ToolGroup

# ---------------------------------------------------------------------------
# Fake agent implementing the exact McpAgent image-gen API contract
# ---------------------------------------------------------------------------


class _FakeImageGenAgent:
    def __init__(
        self,
        name: str = "dev",
        *,
        current_spec: str | None = None,
        supported: bool = True,
        available_credentials: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self._current_spec = current_spec
        self._supported = supported
        self._override: str | None = current_spec
        self._creds = (
            dict(available_credentials)
            if available_credentials is not None
            else {
                "codexresponses": "Codex OAuth",
                "xai": "xAI OAuth",
            }
        )
        self.set_calls: list[str | None] = []
        self.options_calls: int = 0

    @property
    def image_gen_model(self) -> str | None:
        return self._current_spec

    @property
    def image_gen_supported(self) -> bool:
        return self._supported

    @property
    def image_gen_override(self) -> str | None:
        return self._override

    def _resolve_for_backend(self, spec: str) -> ResolvedImageGenModel:
        return resolve_image_gen_model(spec, validate_credentials=False)

    def image_gen_model_options(self) -> list[ImageGenModelOption]:
        self.options_calls += 1
        out: list[ImageGenModelOption] = []

        # Auto resolves to first available backend in priority order
        auto_resolved: ResolvedImageGenModel | None = None
        auto_cred: str | None = None
        for cand in KNOWN_IMAGE_GEN_MODELS:
            res = self._resolve_for_backend(cand)
            if res.backend in self._creds:
                auto_resolved = res
                auto_cred = self._creds[res.backend]
                break

        if auto_resolved is not None:
            out.append(
                ImageGenModelOption(IMAGE_GEN_AUTO_SPEC, auto_resolved, auto_cred, None, None)
            )
        else:
            out.append(
                ImageGenModelOption(
                    IMAGE_GEN_AUTO_SPEC,
                    None,
                    None,
                    "No image generation credentials found.",
                    "Sign in with `fast-agent auth provider login codex` or set OPENAI_API_KEY.",
                )
            )

        hints_by_backend = {
            "codexresponses": (
                "Codex credentials are missing for image generation.",
                "Sign in with: fast-agent auth provider login codex",
            ),
            "openai": (
                "OPENAI_API_KEY is required for openai.* image generation.",
                "Set OPENAI_API_KEY or use `codexresponses.gpt-image-2.6-flare` with Codex OAuth.",
            ),
            "xai": (
                "xAI credentials are missing for image generation.",
                "Sign in with `fast-agent auth provider login xai` or set XAI_API_KEY.",
            ),
            "google": (
                "GOOGLE_API_KEY is required for google.* image generation.",
                "Set GOOGLE_API_KEY or configure google.api_key in fast-agent.secrets.yaml.",
            ),
        }
        for spec in KNOWN_IMAGE_GEN_MODELS:
            res = self._resolve_for_backend(spec)
            cred = self._creds.get(res.backend)
            if cred:
                out.append(ImageGenModelOption(spec, res, cred, None, None))
            else:
                err, hint = hints_by_backend[res.backend]
                out.append(ImageGenModelOption(spec, res, None, err, hint))
        return out

    def set_image_gen(self, spec: str | None) -> ResolvedImageGenModel | None:
        self.set_calls.append(spec)
        if spec is None:
            self._current_spec = None
            self._override = "off"
            return None
        if not self._supported:
            raise AgentConfigError(f"Image generation is not available for agent '{self.name}'.")
        requested = spec.strip()
        if requested in ("", IMAGE_GEN_AUTO_SPEC):
            for cand in KNOWN_IMAGE_GEN_MODELS:
                res = self._resolve_for_backend(cand)
                if res.backend in self._creds:
                    self._current_spec = res.spec
                    self._override = res.spec
                    return res
            raise ProviderKeyError(
                "No image generation credentials found.",
                "Sign in with `fast-agent auth provider login codex` or set OPENAI_API_KEY.",
            )
        resolved = self._resolve_for_backend(requested)
        if resolved.backend not in self._creds:
            raise ProviderKeyError(
                f"{resolved.backend.upper()} credentials are missing for image generation.",
                f"Configure credentials for {resolved.backend}.",
            )
        self._current_spec = resolved.spec
        self._override = requested
        return resolved


class _FakeProvider:
    def __init__(self, agents: dict[str, Any]) -> None:
        self._agents = agents

    def _agent(self, name: str) -> Any:
        return self._agents[name]

    def agent_names(self) -> list[str]:
        return list(self._agents.keys())

    def registered_agents(self) -> dict[str, Any]:
        return dict(self._agents)


# ---------------------------------------------------------------------------
# 1. Parser, Policy, Completion & Classic TUI Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("/image-gen", ImageGenCommand(action="sheet")),
        ("/imagegen", ImageGenCommand(action="sheet")),
        ("/image-gen   ", ImageGenCommand(action="sheet")),
        ("/image-gen status", ImageGenCommand(action="status")),
        ("/imagegen STATUS", ImageGenCommand(action="status")),
        ("/image-gen off", ImageGenCommand(action="off")),
        ("/image-gen OFF", ImageGenCommand(action="off")),
        ("/image-gen auto", ImageGenCommand(action="set", spec="auto")),
        (
            "/image-gen codexresponses.gpt-image-2.6-flare",
            ImageGenCommand(action="set", spec="codexresponses.gpt-image-2.6-flare"),
        ),
        (
            "/image-gen openai.gpt-image-2.6-flare?quality=high",
            ImageGenCommand(action="set", spec="openai.gpt-image-2.6-flare?quality=high"),
        ),
        (
            "/image-gen google.gemini-nano-banana-3?resolution=4k&complexity=high",
            ImageGenCommand(
                action="set",
                spec="google.gemini-nano-banana-3?resolution=4k&complexity=high",
            ),
        ),
        ("/image-gen help", ImageGenCommand(action="help")),
        ("/image-gen --help", ImageGenCommand(action="help")),
        ("/image-gen ?", ImageGenCommand(action="help")),
    ],
)
def test_parse_image_gen_command_all_forms(raw: str, expected: ImageGenCommand) -> None:
    parsed = parse_special_input(raw)
    assert is_command_payload(parsed)
    assert parsed == expected


@pytest.mark.parametrize(
    "raw",
    [
        "/image-gen status extra",
        "/image-gen off now",
        "/image-gen openai extra",
    ],
)
def test_parse_image_gen_command_rejects_extra_tokens(raw: str) -> None:
    parsed = parse_special_input(raw)
    assert isinstance(parsed, ImageGenCommand)
    assert parsed.error is not None
    assert "Usage: /image-gen" in parsed.error


def test_slash_policy_mid_turn_classification() -> None:
    assert classify_live_slash_input("/image-gen", is_turn_active=True) == "IMMEDIATE"
    assert classify_live_slash_input("/imagegen", is_turn_active=True) == "IMMEDIATE"
    assert classify_live_slash_input("/image-gen status", is_turn_active=True) == "DEFER"
    assert classify_live_slash_input("/image-gen off", is_turn_active=True) == "DEFER"
    assert classify_live_slash_input("/image-gen auto", is_turn_active=True) == "DEFER"
    assert (
        classify_live_slash_input(
            "/image-gen codexresponses.gpt-image-2.6-flare",
            is_turn_active=True,
        )
        == "DEFER"
    )


def test_live_slash_completion_and_ghost_hint() -> None:
    completer = AgentCompleter(
        agents=["dev"],
        current_agent="dev",
        live_extra_commands=LIVE_EXTRA_COMMANDS,
    )
    top_items = list(completer.get_completions(Document("/image-"), CompleteEvent()))
    assert [c.text for c in top_items] == ["image-gen"]

    sub_items = list(completer.get_completions(Document("/image-gen "), CompleteEvent()))
    sub_texts = [c.text for c in sub_items]
    assert "auto" in sub_texts
    assert "off" in sub_texts
    assert "status" in sub_texts
    for spec in KNOWN_IMAGE_GEN_MODELS:
        assert spec in sub_texts

    filtered = list(completer.get_completions(Document("/image-gen sunburst"), CompleteEvent()))
    assert [c.text for c in filtered] == [
        "codexresponses.gpt-image-2.6-sunburst",
        "openai.gpt-image-2.6-sunburst",
    ]

    alias_filtered = list(completer.get_completions(Document("/imagegen grok"), CompleteEvent()))
    assert [c.text for c in alias_filtered] == ["xai.grok-imagine-image-2.0"]

    assert derive_ghost_hint("/image-gen ") == "[auto|off|status|<model>]"
    assert derive_ghost_hint("/imagegen ") == "[auto|off|status|<model>]"
    assert derive_ghost_hint("/image-gen auto ") is None


@pytest.mark.asyncio
async def test_classic_tui_prints_live_only_notice(capsys: pytest.CaptureFixture[str]) -> None:
    from fast_agent.ui.interactive import command_dispatch

    parsed = parse_special_input("/image-gen")
    assert isinstance(parsed, ImageGenCommand)
    assert is_concurrent_safe_command(parsed) is True

    from typing import cast

    res = await command_dispatch._dispatch_image_gen_payload(parsed, cast("Any", None))
    assert res is not None and res.handled is True
    captured = capsys.readouterr().out
    assert "/image-gen" in captured
    assert "--live" in captured


# ---------------------------------------------------------------------------
# 2. ImageGenSheet Behavior & Layout Tests
# ---------------------------------------------------------------------------


def test_sheet_rows_title_detail_and_enter_available_vs_unavailable() -> None:
    agent = _FakeImageGenAgent(
        current_spec=None,
        available_credentials={"codexresponses": "Codex OAuth"},
    )
    opts = agent.image_gen_model_options()
    sheet = ImageGenSheet(agent, options=opts)

    frame = sheet.frame()
    assert frame.title == "Image generation · off"
    assert frame.rows[0].label == "auto → codexresponses.gpt-image-2.6-flare"
    assert frame.rows[0].state_glyph == "✓"
    assert frame.rows[0].trail == "Codex OAuth"
    assert all(r.marked is False for r in frame.rows)

    # Move past both Codex models to the unavailable OpenAI Flare row.
    sheet.handle(KeyEvent("down"))
    sheet.handle(KeyEvent("down"))
    sheet.handle(KeyEvent("down"))
    unavail_frame = sheet.frame()
    unavail_row = unavail_frame.rows[unavail_frame.cursor]
    assert unavail_row.label == "openai.gpt-image-2.6-flare"
    assert unavail_row.state_glyph == "✗"
    assert unavail_row.trail == "no OPENAI_API_KEY"
    assert unavail_frame.detail is not None
    detail_text = "\n".join(line.plain for line in unavail_frame.detail.lines)
    assert "openai" in detail_text
    assert "gpt-image-2.6-flare" in detail_text
    assert "transparent" in detail_text
    assert "mask" in detail_text
    assert "svg/gif" in detail_text
    assert "OPENAI_API_KEY" in detail_text

    # Enter on unavailable row shows hint in status, does NOT call set_image_gen, and stays open
    step_unavail = sheet.handle(KeyEvent("enter"))
    assert step_unavail is not None and step_unavail.done is False
    assert agent.set_calls == []
    assert "OPENAI_API_KEY" in sheet.frame().status

    # Move up to Sunburst and select it using only Codex OAuth.
    sheet.handle(KeyEvent("up"))
    step_ok = sheet.handle(KeyEvent("enter"))
    assert step_ok is not None and step_ok.done is True
    assert agent.set_calls == ["codexresponses.gpt-image-2.6-sunburst"]
    assert isinstance(step_ok.result, ImageGenSheetResult)
    assert step_ok.result == ImageGenSheetResult(
        changed=True,
        spec="codexresponses.gpt-image-2.6-sunburst",
        credential="Codex OAuth",
    )


def test_sheet_ctrl_space_toggles_and_esc_returns_result() -> None:
    agent = _FakeImageGenAgent(
        current_spec="xai.grok-imagine-image-2.0",
        available_credentials={
            "codexresponses": "Codex OAuth",
            "xai": "xAI OAuth",
        },
    )
    sheet = ImageGenSheet(agent, options=agent.image_gen_model_options())

    f0 = sheet.frame()
    assert f0.title == "Image generation · on · xai.grok-imagine-image-2.0"
    # Initial cursor jumps to current model row and marks it ●
    cur_row = f0.rows[f0.cursor]
    assert cur_row.label == "xai.grok-imagine-image-2.0"
    assert cur_row.marked is True

    # First ctrl+space disables image-gen in-place
    step1 = sheet.handle(KeyEvent("ctrl_space"))
    assert step1 is not None and step1.done is False
    assert agent.image_gen_model is None
    assert sheet.frame().title == "Image generation · off"
    assert sheet.frame().status == "Image generation off"
    assert all(r.marked is False for r in sheet.frame().rows)

    # Second ctrl+space re-enables the previously pinned model
    step2 = sheet.handle(KeyEvent("ctrl_space"))
    assert step2 is not None and step2.done is False
    assert agent.image_gen_model == "xai.grok-imagine-image-2.0"
    assert sheet.frame().title == "Image generation · on · xai.grok-imagine-image-2.0"

    # Toggle off once more, then Esc closes and returns changed=True with spec=None
    sheet.handle(KeyEvent("ctrl_space"))
    close_step = sheet.handle(KeyEvent("escape"))
    assert close_step is not None and close_step.done is True
    assert close_step.result == ImageGenSheetResult(changed=True, spec=None, credential=None)


def test_sheet_filter_and_turn_active_guard() -> None:
    agent = _FakeImageGenAgent(current_spec=None)
    turn_active = True
    sheet = ImageGenSheet(
        agent,
        options=agent.image_gen_model_options(),
        is_turn_active=lambda: turn_active,
    )

    hints_txt = format_hints_plain(sheet.frame().hints)
    assert "enter after turn" in hints_txt
    assert "ctrl+space after turn" in hints_txt

    # Mid-turn Enter & Ctrl+Space do not mutate
    assert sheet.handle(KeyEvent("enter")).done is False  # type: ignore[union-attr]
    assert "wait for active turn" in sheet.frame().status
    assert sheet.handle(KeyEvent("ctrl_space")).done is False  # type: ignore[union-attr]
    assert agent.set_calls == []

    # Type filter query; first Esc clears filter; second Esc closes with changed=False
    sheet.handle(TextEvent("grok"))
    assert sheet.frame().query == "grok"
    assert [r.label for r in sheet.frame().rows] == ["xai.grok-imagine-image-2.0"]

    esc1 = sheet.handle(KeyEvent("escape"))
    assert esc1 is not None and esc1.done is False
    assert sheet.frame().query == ""
    assert len(sheet.frame().rows) == 1 + len(KNOWN_IMAGE_GEN_MODELS)

    esc2 = sheet.handle(KeyEvent("escape"))
    assert esc2 is not None and esc2.done is True
    assert esc2.result == ImageGenSheetResult(changed=False, spec=None, credential=None)


@pytest.mark.asyncio
async def test_sheet_initial_effect_loads_via_to_thread_and_renders_cleanly_at_all_widths() -> None:
    agent = _FakeImageGenAgent(current_spec="xai.grok-imagine-image-2.0")
    sheet = ImageGenSheet(agent)

    # Before initial_effect runs, loading state is visible
    loading_frame = sheet.frame()
    assert loading_frame.rows == ()
    assert "Checking image generation credentials" in loading_frame.empty_message
    eff = sheet.initial_effect()
    assert eff is not None
    await eff()
    assert agent.options_calls == 1

    loaded_frame = sheet.frame()
    assert len(loaded_frame.rows) == 1 + len(KNOWN_IMAGE_GEN_MODELS)
    assert loaded_frame.rows[loaded_frame.cursor].label == "xai.grok-imagine-image-2.0"

    g = resolve_glyph_set("unicode")
    for cols in (120, 72, 40):
        rendered = layout_frame(loaded_frame, cols, max_rows=20, glyphs=g, no_color=False)
        assert rendered
        for ln, _ in rendered:
            plain = ln.plain.replace(CARET_SENTINEL, "")
            assert cell_len(plain) <= cols, f"Overflow at {cols} cols: {plain!r}"
            ansi = render_text_ansi16(ln, no_color=False)
            assert "38;2;" not in ansi
            assert "48;2;" not in ansi


def test_tools_sheet_builtin_group_mentions_image_gen() -> None:
    entry = ToolEntry(
        tier="callable",
        name="generate_image",
        python_name="generate_image",
        source="builtin",
        description="Generate image",
        stub="async def generate_image(prompt: str) -> dict: ...",
        stub_tokens=20,
        context_tokens=0,
        seen=False,
        deferred=False,
        discovered=False,
        in_draft=False,
    )
    model = ToolCapabilityModel(
        groups=(ToolGroup(key="builtin", kind="builtin", entries=(entry,)),),
        surface_tokens=0,
        searchable_tokens=0,
        code_tool="execute_code",
    )
    sheet = ToolCapabilitySheet(model, intent="explore")
    # Move cursor onto the group header (index 0)
    sheet.handle(KeyEvent("up"))
    detail = sheet.frame().detail
    assert detail is not None
    detail_plain = "\n".join(line.plain for line in detail.lines)
    assert "/image-gen" in detail_plain


# ---------------------------------------------------------------------------
# 3. _live_image_gen Dispatch Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_live_image_gen_dispatch_status_set_off_errors_and_sheet() -> None:
    store = SessionActivityStore()
    store.world.agent_name = "dev"
    reducer = ActivityReducer(store)
    agent = _FakeImageGenAgent(
        "dev",
        current_spec=None,
        available_credentials={"codexresponses": "Codex OAuth", "openai": "OpenAI API key"},
    )
    provider = _FakeProvider({"dev": agent})
    plain_io = LiveCommandIO(store=store, reducer=reducer, agent_name="dev")

    # 1. Bare /image-gen without sheet host falls back to one-line status
    out_bare = await dispatch_live_slash_command(
        "/image-gen",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=plain_io,
        store=store,
        reducer=reducer,
    )
    assert out_bare.handled is True
    assert plain_io.emitted_messages[-1].plain_text() == "Image generation off"
    assert plain_io.emitted_messages[-1].right_info == "image-gen"

    # 2. /image-gen auto enables and pins to resolved spec with credential
    plain_io.emitted_messages.clear()
    await dispatch_live_slash_command(
        "/image-gen auto",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=plain_io,
        store=store,
        reducer=reducer,
    )
    msg_auto = plain_io.emitted_messages[-1]
    assert msg_auto.right_info == "image-gen"
    assert (
        msg_auto.plain_text()
        == "Image generation on · codexresponses.gpt-image-2.6-flare (Codex OAuth)"
    )
    assert agent.image_gen_model == "codexresponses.gpt-image-2.6-flare"

    # 3. /image-gen <spec>?quality=high preserves query overrides
    plain_io.emitted_messages.clear()
    await dispatch_live_slash_command(
        "/image-gen openai.gpt-image-2.6-flare?quality=high",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=plain_io,
        store=store,
        reducer=reducer,
    )
    msg_q = plain_io.emitted_messages[-1]
    assert msg_q.right_info == "image-gen"
    assert "Image generation on · openai.gpt-image-2.6-flare (OpenAI API key)" in msg_q.plain_text()
    assert "quality=high" in msg_q.plain_text()
    assert agent.image_gen_override == "openai.gpt-image-2.6-flare?quality=high"

    # 4. /image-gen status shows current spec & credential
    plain_io.emitted_messages.clear()
    await dispatch_live_slash_command(
        "/image-gen status",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=plain_io,
        store=store,
        reducer=reducer,
    )
    assert (
        plain_io.emitted_messages[-1].plain_text()
        == "Image generation on · openai.gpt-image-2.6-flare (OpenAI API key)"
    )

    # 5. Error paths: ProviderKeyError (shows message + hint) and ValueError (leave state intact)
    plain_io.emitted_messages.clear()
    await dispatch_live_slash_command(
        "/image-gen google.gemini-nano-banana-3",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=plain_io,
        store=store,
        reducer=reducer,
    )
    err_key = plain_io.emitted_messages[-1]
    assert err_key.channel == "error"
    assert err_key.right_info == "image-gen"
    assert "GOOGLE credentials are missing" in err_key.plain_text()
    assert "Configure credentials for google" in err_key.plain_text()
    assert agent.image_gen_model == "openai.gpt-image-2.6-flare"

    plain_io.emitted_messages.clear()
    await dispatch_live_slash_command(
        "/image-gen bogus-model-name",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=plain_io,
        store=store,
        reducer=reducer,
    )
    err_val = plain_io.emitted_messages[-1]
    assert err_val.channel == "error"
    assert "Unrecognized image generation model" in err_val.plain_text()
    assert agent.image_gen_model == "openai.gpt-image-2.6-flare"

    # 6. /image-gen off disables
    plain_io.emitted_messages.clear()
    await dispatch_live_slash_command(
        "/image-gen off",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=plain_io,
        store=store,
        reducer=reducer,
    )
    assert plain_io.emitted_messages[-1].plain_text() == "Image generation off"
    assert agent.image_gen_model is None

    # 7. Bare /image-gen with sheet host opens ImageGenSheet and emits final status on selection
    async def _drive_sheet(sheet: Any) -> Any:
        assert isinstance(sheet, ImageGenSheet)
        eff = sheet.initial_effect()
        if eff is not None:
            await eff()
        step = sheet.handle(KeyEvent("enter"))
        assert step is not None and step.done is True
        return step.result

    sheet_io = LiveCommandIO(
        store=store,
        reducer=reducer,
        run_sheet_callback=_drive_sheet,
        agent_name="dev",
    )
    await dispatch_live_slash_command(
        "/image-gen",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=sheet_io,
        store=store,
        reducer=reducer,
    )
    assert (
        sheet_io.emitted_messages[-1].plain_text()
        == "Image generation on · codexresponses.gpt-image-2.6-flare (Codex OAuth)"
    )


# ---------------------------------------------------------------------------
# 4. Headless WorkbenchApp Textual Pilot Check
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workbench_headless_pilot_renders_and_drives_image_gen_sheet() -> None:
    store = SessionActivityStore()
    agent = _FakeImageGenAgent("agent", current_spec=None)
    app = WorkbenchApp(
        store=store,
        default_agent="agent",
        available_agents=["agent"],
        allow_mode_switch=True,
    )
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()

        # Verify composer slash completion knows /image-gen
        from fast_agent.ui.live.widgets import LiveComposer

        await pilot.press("/", "i", "m", "a", "g", "e", "-")
        await pilot.pause()
        await pilot.press("tab")
        await pilot.pause()
        comp = app.query_one("#live-composer", LiveComposer)
        assert comp.text == "/image-gen "

        # Open ImageGenSheet in WorkbenchApp and drive selection
        sheet = ImageGenSheet(agent)
        sheet_task = asyncio.create_task(app.run_sheet(sheet))
        await pilot.pause()
        await asyncio.sleep(0.16)  # allow initial_effect + SheetHost arming window
        await pilot.pause()

        sheet_widget = app.query_one(WorkbenchSheetWidget)
        rendered_frame = sheet_widget.host.frame(cols=100)
        assert rendered_frame.title == "Image generation · off"
        assert rendered_frame.rows[0].label == "auto → codexresponses.gpt-image-2.6-flare"

        await pilot.press("enter")
        await pilot.pause()
        result = await asyncio.wait_for(sheet_task, timeout=1.0)
        assert isinstance(result, ImageGenSheetResult)
        assert result == ImageGenSheetResult(
            changed=True,
            spec="codexresponses.gpt-image-2.6-flare",
            credential="Codex OAuth",
        )
        assert agent.image_gen_model == "codexresponses.gpt-image-2.6-flare"
