"""Unit and Textual pilot tests for responsive inline image sizing in live fullscreen mode."""

from __future__ import annotations

import io
import logging
from typing import TYPE_CHECKING

import pytest
from PIL import Image
from textual.app import App, ComposeResult
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Static
from textual_image._terminal import CellSize, TerminalCapabilities

from fast_agent.config import TerminalImageSettings, get_settings
from fast_agent.ui.live.model import ImageBlockItem, SessionActivityStore
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer
from fast_agent.ui.live.widgets import (
    _IMAGE_RESIZE_DEBOUNCE_S,
    ImageBlockWidget,
    _build_live_image_widget,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.terminal_images import probe as probe_module
from fast_agent.ui.terminal_images import renderer as terminal_image_renderer
from fast_agent.ui.terminal_images.renderer import (
    ImageArtifact,
    resolve_render_dimensions_for_viewport,
)

if TYPE_CHECKING:
    from textual.widget import Widget


def _png_bytes(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (90, 150, 210)).save(buf, format="PNG")
    return buf.getvalue()


def _styled_dims(view: Widget) -> tuple[int, int]:
    width = view.styles.width
    height = view.styles.height
    assert width is not None and height is not None
    return int(width.value), int(height.value)


@pytest.fixture
def stub_terminal_image_env(monkeypatch: pytest.MonkeyPatch) -> TerminalImageSettings:
    """Prevent any real TTY escape probing and pin deterministic 10x20px cell geometry."""
    caps = TerminalCapabilities(cell_size=CellSize(10, 20), sixel=False, tgp=False)
    monkeypatch.setattr(probe_module.terminal.probe_terminal, "_result", caps, raising=False)
    monkeypatch.setattr(
        probe_module,
        "prepare_terminal_image_probe",
        lambda: setattr(probe_module.terminal.probe_terminal, "_result", caps),
    )
    monkeypatch.setattr(
        terminal_image_renderer,
        "_terminal_viewport_geometry",
        lambda: (80, 24, 10.0, 20.0),
    )
    cfg = get_settings()
    monkeypatch.setattr(cfg.logger.terminal_images, "enabled", True)
    monkeypatch.setattr(cfg.logger.terminal_images, "backend", "halfcell")
    monkeypatch.setattr(cfg.logger.terminal_images, "width", "80%")
    monkeypatch.setattr(cfg.logger.terminal_images, "height", "auto")
    return cfg.logger.terminal_images


def test_viewport_sizing_shrinks_and_grows_preserving_aspect_ratio() -> None:
    artifact = ImageArtifact(
        data=_png_bytes(1200, 800),
        mime_type="image/png",
        label="landscape",
    )
    settings = TerminalImageSettings(width="80%", height="auto")

    mid_cols, mid_rows = resolve_render_dimensions_for_viewport(
        artifact,
        settings,
        cols=100,
        rows=40,
        cell_width_px=10.0,
        cell_height_px=20.0,
    )
    shrunk_cols, shrunk_rows = resolve_render_dimensions_for_viewport(
        artifact,
        settings,
        cols=50,
        rows=24,
        cell_width_px=10.0,
        cell_height_px=20.0,
    )
    grown_cols, grown_rows = resolve_render_dimensions_for_viewport(
        artifact,
        settings,
        cols=150,
        rows=60,
        cell_width_px=10.0,
        cell_height_px=20.0,
    )

    assert isinstance(mid_cols, int) and isinstance(mid_rows, int)
    assert isinstance(shrunk_cols, int) and isinstance(shrunk_rows, int)
    assert isinstance(grown_cols, int) and isinstance(grown_rows, int)
    assert shrunk_cols < mid_cols < grown_cols
    assert shrunk_rows < mid_rows < grown_rows
    assert (mid_cols, mid_rows) == (72, 24)
    assert (shrunk_cols, shrunk_rows) == (40, 13)
    assert (grown_cols, grown_rows) == (108, 36)


def test_viewport_sizing_caps_at_one_to_one_pixels_without_upscaling() -> None:
    # 200x120 px at 10x20 px/cell => 20x6 cells at 1:1
    artifact = ImageArtifact(
        data=_png_bytes(200, 120),
        mime_type="image/png",
        label="small",
    )
    settings = TerminalImageSettings(width="80%", height="auto")

    normal = resolve_render_dimensions_for_viewport(
        artifact, settings, cols=100, rows=40, cell_width_px=10.0, cell_height_px=20.0
    )
    huge = resolve_render_dimensions_for_viewport(
        artifact, settings, cols=240, rows=80, cell_width_px=10.0, cell_height_px=20.0
    )
    tiny = resolve_render_dimensions_for_viewport(
        artifact, settings, cols=15, rows=20, cell_width_px=10.0, cell_height_px=20.0
    )

    assert normal == (20, 6)
    assert huge == (20, 6)
    assert tiny == (12, 4)


def test_viewport_sizing_respects_percent_cell_and_artifact_bounds() -> None:
    png = _png_bytes(1000, 500)
    pct_settings = TerminalImageSettings(width="50%", height="40%")
    base_artifact = ImageArtifact(data=png, mime_type="image/png", label="pct")

    assert resolve_render_dimensions_for_viewport(
        base_artifact, pct_settings, cols=100, rows=40, cell_width_px=10.0, cell_height_px=20.0
    ) == (50, 12)
    assert resolve_render_dimensions_for_viewport(
        base_artifact, pct_settings, cols=60, rows=40, cell_width_px=10.0, cell_height_px=20.0
    ) == (30, 8)

    # Explicit cell bounds clamp down when viewport shrinks below them
    cell_settings = TerminalImageSettings(width=50, height=20)
    assert resolve_render_dimensions_for_viewport(
        base_artifact, cell_settings, cols=100, rows=40, cell_width_px=10.0, cell_height_px=20.0
    ) == (50, 12)
    assert resolve_render_dimensions_for_viewport(
        base_artifact, cell_settings, cols=30, rows=40, cell_width_px=10.0, cell_height_px=20.0
    ) == (30, 8)

    # Artifact explicit width/height tightens but never exceeds settings bounds
    narrow_artifact = ImageArtifact(data=png, mime_type="image/png", label="hint", width=24)
    assert resolve_render_dimensions_for_viewport(
        narrow_artifact,
        TerminalImageSettings(width="80%", height="auto"),
        cols=100,
        rows=40,
        cell_width_px=10.0,
        cell_height_px=20.0,
    ) == (24, 6)

    wide_hint = ImageArtifact(data=png, mime_type="image/png", label="wide-hint", width="100%")
    assert resolve_render_dimensions_for_viewport(
        wide_hint,
        TerminalImageSettings(width="60%", height="auto"),
        cols=100,
        rows=40,
        cell_width_px=10.0,
        cell_height_px=20.0,
    ) == (60, 15)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("backend", "herdr_env"),
    [
        ("halfcell", "0"),
        ("halfcell", "1"),
        ("unicode", "0"),
    ],
)
async def test_pilot_image_block_widget_resizes_with_window_and_debounces(
    monkeypatch: pytest.MonkeyPatch,
    stub_terminal_image_env: TerminalImageSettings,
    backend: str,
    herdr_env: str,
) -> None:
    monkeypatch.setenv("HERDR_ENV", herdr_env)
    monkeypatch.setattr(stub_terminal_image_env, "backend", backend)

    # 480x320 px => 48x16 cells at 1:1 (10x20 px/cell)
    item = ImageBlockItem(
        item_id="img-1",
        turn_id="turn-1",
        data=_png_bytes(480, 320),
        mime_type="image/png",
        label="chart.png",
        caption="chart.png",
    )

    class SingleImageApp(App[None]):
        def compose(self) -> ComposeResult:
            with VerticalScroll():
                yield ImageBlockWidget(item, id="img-block")

    app = SingleImageApp()
    async with app.run_test(size=(50, 24)) as pilot:
        await pilot.pause()
        block = app.query_one("#img-block", ImageBlockWidget)
        view = block.query_one(".live-image-view")

        # Initial fit at 50x24: max_cols=40 (400px), max_rows=14 (280px) -> 40x13 cells
        assert _styled_dims(view) == (40, 13)
        assert (view.size.width, view.size.height) == (40, 13)

        # Rapid intermediate resizes should coalesce until the debounce window elapses
        await pilot.resize_terminal(36, 20)
        await pilot.resize_terminal(30, 16)
        assert _styled_dims(view) == (40, 13)

        await pilot.pause(_IMAGE_RESIZE_DEBOUNCE_S + 0.06)
        # At 30x16: max_cols=24 (240px), max_rows=10 (200px) -> 24x8 cells
        assert _styled_dims(view) == (24, 8)
        assert (view.size.width, view.size.height) == (24, 8)

        # Grow window: image grows up to its 1:1 cap (48x16)
        await pilot.resize_terminal(90, 36)
        await pilot.pause(_IMAGE_RESIZE_DEBOUNCE_S + 0.06)
        assert _styled_dims(view) == (48, 16)
        assert (view.size.width, view.size.height) == (48, 16)

        # Growing further past 1:1 keeps dimensions unchanged without style churn
        applied_before = block._applied_dims
        await pilot.resize_terminal(120, 44)
        await pilot.pause(_IMAGE_RESIZE_DEBOUNCE_S + 0.06)
        assert block._applied_dims == applied_before
        assert _styled_dims(view) == (48, 16)


@pytest.mark.asyncio
async def test_pilot_image_block_uses_container_content_width_and_height_only_resize(
    monkeypatch: pytest.MonkeyPatch,
    stub_terminal_image_env: TerminalImageSettings,
) -> None:
    monkeypatch.setattr(stub_terminal_image_env, "backend", "unicode")
    monkeypatch.setattr(stub_terminal_image_env, "width", "100%")
    monkeypatch.setattr(stub_terminal_image_env, "height", "auto")

    item = ImageBlockItem(
        item_id="img-user",
        turn_id="turn-1",
        data=_png_bytes(800, 400),
        mime_type="image/png",
        label="diagram.png",
        role="user",  # adds 2-cell left padding on ImageBlockWidget
    )

    class SidebarApp(App[None]):
        DEFAULT_CSS = """
        #sidebar { width: 30; height: 100%; }
        #content { width: 1fr; height: 1fr; }
        """

        def compose(self) -> ComposeResult:
            with Horizontal():
                yield Static("sidebar", id="sidebar")
                with VerticalScroll(id="content"):
                    yield ImageBlockWidget(item, id="img-block")

    app = SidebarApp()
    async with app.run_test(size=(90, 40)) as pilot:
        await pilot.pause()
        sidebar = app.query_one("#sidebar", Static)
        view = app.query_one(".live-image-view")

        # Available width = 90 - 30 (sidebar) - 2 (user-image padding) = 58 cols (not 90!)
        assert _styled_dims(view) == (58, 14)

        # Height-only terminal resize (90x40 -> 90x16) shrinks image height & width proportionally
        await pilot.resize_terminal(90, 16)
        await pilot.pause(_IMAGE_RESIZE_DEBOUNCE_S + 0.06)
        assert _styled_dims(view) == (40, 10)

        # Hiding sidebar widens container without changing terminal size (90x40)
        await pilot.resize_terminal(90, 40)
        await pilot.pause(_IMAGE_RESIZE_DEBOUNCE_S + 0.06)
        assert _styled_dims(view) == (58, 14)
        sidebar.display = False
        await pilot.pause(_IMAGE_RESIZE_DEBOUNCE_S + 0.06)
        # Available width = 90 - 2 (user-image padding) -> 80 (1:1 cap for 800px)
        assert _styled_dims(view) == (80, 20)


@pytest.mark.asyncio
async def test_workbench_app_resizes_mounted_image_and_survives_errors(
    monkeypatch: pytest.MonkeyPatch,
    stub_terminal_image_env: TerminalImageSettings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(stub_terminal_image_env, "backend", "halfcell")

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("generate", agent_name="agent")
    reducer.add_image_block(
        _png_bytes(600, 400),
        "image/png",
        label="gen.png",
        caption="gen.png",
    )
    reducer.add_image_block(
        b"not-a-valid-png",
        "image/png",
        label="broken.png",
        caption="broken.png",
    )
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store)
    with caplog.at_level(logging.DEBUG):
        async with app.run_test(size=(100, 40)) as pilot:
            await pilot.pause()
            views = list(app.query(".live-image-view"))
            assert len(views) == 1
            view = views[0]
            initial_w, _ = _styled_dims(view)
            assert initial_w == 60

            await pilot.resize_terminal(50, 24)
            await pilot.pause(_IMAGE_RESIZE_DEBOUNCE_S + 0.06)
            shrunk_w, _ = _styled_dims(view)
            assert shrunk_w < initial_w

            # Force a sizing error on next resize and verify app does not crash
            def boom(*_args: object, **_kwargs: object) -> tuple[int, int]:
                raise RuntimeError("boom")

            monkeypatch.setattr(
                terminal_image_renderer,
                "resolve_render_dimensions_for_viewport",
                boom,
            )
            await pilot.resize_terminal(70, 30)
            await pilot.pause(_IMAGE_RESIZE_DEBOUNCE_S + 0.06)
            assert view.is_mounted


def test_build_live_image_widget_supports_all_backends(
    monkeypatch: pytest.MonkeyPatch,
    stub_terminal_image_env: TerminalImageSettings,
) -> None:
    import textual_image.widget as ti_widget

    item = ImageBlockItem(
        item_id="img-b",
        turn_id="turn-b",
        data=_png_bytes(160, 120),
        mime_type="image/png",
        label="test.png",
    )
    expected: list[tuple[str, str, type[Widget]]] = [
        ("kitty", "0", ti_widget.TGPImage),
        ("sixel", "0", ti_widget.SixelImage),
        ("halfcell", "0", ti_widget.HalfcellImage),
        ("unicode", "0", ti_widget.UnicodeImage),
    ]
    for backend, herdr_env, cls in expected:
        monkeypatch.setenv("HERDR_ENV", herdr_env)
        monkeypatch.setattr(stub_terminal_image_env, "backend", backend)
        widget = _build_live_image_widget(item, viewport=(80, 30))
        assert isinstance(widget, cls)

    monkeypatch.setenv("HERDR_ENV", "1")
    monkeypatch.setattr(stub_terminal_image_env, "backend", "halfcell")
    herdr_widget = _build_live_image_widget(item, viewport=(80, 30))
    assert isinstance(herdr_widget, ti_widget.BaseImage)
    assert type(herdr_widget).__name__ == "_HerdrHalfcellWidget"


def test_stream_renderer_scrollback_image_path_unaffected(
    monkeypatch: pytest.MonkeyPatch,
    stub_terminal_image_env: TerminalImageSettings,
) -> None:
    monkeypatch.setattr(stub_terminal_image_env, "backend", "unicode")
    buf = io.StringIO()
    stream_renderer = PrimaryStreamRenderer(buf, cols=80)
    item = ImageBlockItem(
        item_id="img-s",
        turn_id="turn-s",
        data=_png_bytes(120, 80),
        mime_type="image/png",
        label="scrollback.png",
    )
    lines = stream_renderer._render_image_scrollback_lines(item)
    assert len(lines) > 0
