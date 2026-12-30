"""Contract tests for `--live` inline images, Markdown links/syntax, and Mermaid/plugin hooks."""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp.types import TextContent
from PIL import Image
from rich.text import Text

from fast_agent.command_actions import PluginCommandActionSpec
from fast_agent.core.agent_app import AgentApp
from fast_agent.plugins.models import PluginPostUserTurnSpec
from fast_agent.types import PromptMessageExtended
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.live.display_adapter import LiveDisplay
from fast_agent.ui.live.model import (
    AssistantProseItem,
    ImageBlockItem,
    SessionActivityStore,
)
from fast_agent.ui.live.reducer import ActivityReducer
from fast_agent.ui.live.renderers import (
    _render_markdown_prose_text,
    render_item_parts,
    split_markdown_fences,
)
from fast_agent.ui.live.stream_renderer import PrimaryStreamRenderer, render_text_ansi16
from fast_agent.ui.live.styles import (
    highlight_code_ansi16,
    render_trusted_markup_ansi16,
    resolve_style,
)
from fast_agent.ui.live.workbench_app import WorkbenchApp
from fast_agent.ui.terminal_images import ImageArtifact

if TYPE_CHECKING:
    from pathlib import Path


def _sample_png_bytes(size: tuple[int, int] = (320, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (240, 140, 80)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
async def test_image_block_widget_mounts_inline_image_without_swallowing_errors() -> None:
    """`ImageBlockWidget` must mount `.live-image-view` with aspect-ratio-aware cell dimensions."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("draw a kitten", agent_name="agent")
    reducer.add_image_block(
        ImageArtifact(
            _sample_png_bytes((512, 512)),
            "image/png",
            label="[IMAGE 1: image/png, 364644 bytes]",
            uri="https://example.com/kitten.png",
        ),
        caption="[IMAGE 1: image/png, 364644 bytes]",
    )
    reducer.end_turn(exit_code=0)

    app = WorkbenchApp(store=store)
    async with app.run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        img_views = list(app.query(".live-image-view"))
        assert len(img_views) == 1
        view = img_views[0]
        assert view.styles.width is not None and view.styles.width.value > 0
        assert view.styles.height is not None and view.styles.height.value > 0
        captions = list(app.query(".image-caption"))
        assert len(captions) == 1
        line = captions[0].render_line(0)
        assert "Image 1 · PNG · " in line.text
        assert "[IMAGE" not in line.text
        cap_ansi = line.render(app.console)
        assert "\x1b]8;" in cap_ansi
        assert "https://example.com/kitten.png" in cap_ansi


def test_image_caption_uses_attachment_size_and_keeps_custom_titles() -> None:
    from fast_agent.ui.live.styles import ASCII_GLYPHS

    uri = "https://example.com/photo.jpg"
    image = ImageBlockItem(
        item_id="photo",
        turn_id="1",
        data=bytes(1536),
        mime_type="image/jpeg",
        label=f"[IMAGE 2: image/jpeg, 1536 bytes, {uri}]",
        uri=uri,
    )
    caption = render_item_parts(image, cols=90)[0].text
    assert caption.plain.strip() == f"▣ Image 2 · JPEG · 1.5 KB · {uri}"
    assert uri in render_text_ansi16(caption)
    image.caption = "Sunrise"
    ascii_caption = render_item_parts(image, cols=90, glyphs=ASCII_GLYPHS, no_color=True)[0].text
    assert ascii_caption.plain.strip() == f"[img] Sunrise . JPEG . 1.5 KB . {uri}"


@pytest.mark.parametrize(
    "target",
    [
        "https://[broken",
        "https://example.org:123456",
        "https://example.org@other.invalid/",
        "javascript:alert(1)",
        "file://remote.invalid/share",
        "file:////remote.invalid/share",
        "//remote.invalid/share",
        "%2F%2Fremote.invalid/share",
        "#heading",
        "?query",
    ],
)
def test_transcript_does_not_publish_unsafe_link_destinations(target: str) -> None:
    rendered = _render_markdown_prose_text(f"[label]({target})", cols=100, no_color=False)
    assert "label" in rendered.plain
    assert "\x1b]8;" not in render_text_ansi16(rendered)
    plugin = render_trusted_markup_ansi16(f"[link={target}]label[/link]")
    assert "\x1b]8;" not in render_text_ansi16(plugin)
    image = ImageBlockItem(item_id="i", turn_id="t", data=b"image", uri=target)
    assert "\x1b]8;" not in render_text_ansi16(render_item_parts(image, cols=80)[0].text)


def test_relative_markdown_targets_link_to_local_files(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    rendered = _render_markdown_prose_text(
        "[notes](README.md) [plot][p] ![thumbnail](out/figure%201.png)\n\n[p]: ../plot.svg#chart",
        cols=100,
        no_color=False,
    )
    ansi = render_text_ansi16(rendered)
    assert f";{(tmp_path / 'README.md').as_uri()}\x1b\\" in ansi
    assert f";{(tmp_path.parent / 'plot.svg').as_uri()}#chart\x1b\\" in ansi
    assert f";{(tmp_path / 'out/figure 1.png').as_uri()}\x1b\\" in ansi


def test_local_image_caption_links_even_when_path_is_clipped(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    image = tmp_path / "preview #1.png"
    image.write_bytes(_sample_png_bytes())
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("preview")
    reducer.finalize_prose("![Chart](preview%20%231.png)")
    [item] = [i for i in store.all_items() if isinstance(i, ImageBlockItem)]
    caption = render_item_parts(item, cols=24, no_color=True)[0].text
    assert "Chart" in caption.plain
    assert image.as_uri() not in caption.plain
    ansi = render_text_ansi16(caption, no_color=True)
    assert f";{image.as_uri()}\x1b\\Chart" in ansi
    assert f";{image.as_uri()}\x1b\\PNG" in ansi


def test_transcript_publishes_local_artifacts_but_auth_links_are_http_only() -> None:
    from fast_agent.mcp.oauth_callback_parse import parse_safe_http_url

    uri = "file:///tmp/preview%20one.html"
    rendered = _render_markdown_prose_text(f"[Preview]({uri})", cols=100, no_color=True)
    monochrome = render_text_ansi16(rendered, no_color=True)
    assert f";{uri}\x1b\\" in monochrome
    assert "\x1b[" not in monochrome
    assert parse_safe_http_url(uri) is None
    assert parse_safe_http_url("https://ex ample.org/auth") is None
    assert parse_safe_http_url("https://example.org/\nlogin") is None
    assert parse_safe_http_url(r"https://example.org\@other.invalid/") is None


@pytest.mark.asyncio
async def test_markdown_links_images_and_formatting_render_in_stream_and_workbench() -> None:
    """Markdown links `[label](url)` and images `![alt](url)` must emit OSC-8 links, not raw syntax."""
    md = (
        "Here's a watercolor kitten drawn using the "
        "[Krea 2 Turbo Space](https://huggingface.co/spaces/wikeeyang/krea2-turbo-hd-v1) "
        "and **[Python Docs](https://en.wikipedia.org/wiki/Python_(programming_language))** "
        "with `huggingface_co__hf_space_invoke`, ~~old~~, and [Ref Link][ref1].\n\n"
        "- [x] Completed step\n"
        "- [ ] Pending step\n"
        "1. Ordered item with <https://fast-agent.ai>\n\n"
        "![Watercolor kitten](https://wikeeyang-krea2-turbo.hf.space/gradio_api/file=/tmp/image.png)\n\n"
        "[ref1]: https://example.org/docs\n"
    )
    rendered = _render_markdown_prose_text(md, cols=100, no_color=False)
    plain = rendered.plain

    assert "](https://" not in plain
    assert "![Watercolor" not in plain
    assert "[ref1]" not in plain
    assert "Krea 2 Turbo Space" in plain
    assert "Python Docs" in plain
    assert "huggingface_co__hf_space_invoke" in plain
    assert "Watercolor kitten" in plain
    assert "✓ Completed step" in plain
    assert "☐ Pending step" in plain
    assert "1. Ordered item with https://fast-agent.ai" in plain

    ansi = render_text_ansi16(rendered)
    # Zero 24-bit RGB SGR in prose; real OSC-8 hyperlinks for every target
    assert "38;2;" not in ansi
    assert "https://huggingface.co/spaces/wikeeyang/krea2-turbo-hd-v1\x1b\\" in ansi
    assert "https://en.wikipedia.org/wiki/Python_(programming_language)\x1b\\" in ansi
    assert "https://wikeeyang-krea2-turbo.hf.space/gradio_api/file=/tmp/image.png\x1b\\" in ansi
    assert "https://example.org/docs\x1b\\" in ansi
    assert "https://fast-agent.ai\x1b\\" in ansi

    # Verify identical parity across PrimaryStreamRenderer and WorkbenchApp
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    reducer.begin_turn("links", agent_name="agent")
    reducer.finalize_prose(md, agent_name="agent")
    reducer.end_turn(exit_code=0)

    out_stream = io.StringIO()
    sr = PrimaryStreamRenderer(out_stream, cols=100, rows=30)
    sr.render(store)
    stream_out = out_stream.getvalue()
    assert "https://huggingface.co/spaces/wikeeyang/krea2-turbo-hd-v1\x1b\\" in stream_out
    assert "](https://" not in stream_out

    app = WorkbenchApp(store=store)
    async with app.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        prose_widgets = list(app.query("AssistantProseWidget PayloadStatic"))
        assert prose_widgets
        wb_ansi = "\n".join(
            prose_widgets[0].render_line(r).render(app.console)
            for r in range(prose_widgets[0].size.height)
        )
        assert "\x1b]8;" in wb_ansi
        assert "https://huggingface.co/spaces/wikeeyang/krea2-turbo-hd-v1" in wb_ansi
        assert "38;2;" not in wb_ansi


def test_split_markdown_fences_handles_mermaid_titles_and_tildes() -> None:
    """Titled fences (` ```mermaid title={...} `) and `~~~` fences must split cleanly."""
    src = (
        "Intro paragraph.\n\n"
        "```mermaid title={Request Flow}\n"
        "flowchart LR\n"
        "  A --> B\n"
        "```\n\n"
        "~~~python\n"
        "x = 1\n"
        "~~~"
    )
    segs = split_markdown_fences(src)
    assert [(s.kind, s.language, s.title) for s in segs] == [
        ("prose", "", ""),
        ("fence", "mermaid", "Request Flow"),
        ("prose", "", ""),
    ][:1] + [
        ("fence", "mermaid", "Request Flow"),
        ("fence", "python", ""),
    ]


def test_mermaid_highlights_complete_literal_edges() -> None:
    code = "A -->> B -.-> C -z-> D"
    text = highlight_code_ansi16(code, "mermaid", no_color=False)
    edge_style = resolve_style("role.peer", no_color=False)

    assert [code[span.start : span.end] for span in text.spans if span.style == edge_style] == [
        "-->>",
        "-.->",
    ]


@pytest.mark.asyncio
async def test_mermaid_links_and_post_turn_plugin_render_images_and_links(tmp_path: Path) -> None:
    """Post-turn plugins (like `mermaid-render`) must render PNG blocks + Rich `[link=...]` lines in `--live`."""
    png_path = tmp_path / "diagram.png"
    png_path.write_bytes(_sample_png_bytes((400, 180)))
    html_path = tmp_path / "diagram.html"
    html_path.write_text("<html></html>", encoding="utf-8")

    plugin_mod = tmp_path / "fake_mermaid_plugin.py"
    plugin_mod.write_text(
        "from fast_agent.command_actions import PluginCommandActionImage\n"
        "from fast_agent.plugins import PluginPostUserTurnOutput\n"
        "async def render_post_turn(ctx):\n"
        f"    return PluginPostUserTurnOutput(\n"
        f"        display='[dim]Flowchart: [/dim][link={html_path.as_uri()}][cyan]Open in browser[/cyan][/link]',\n"
        f"        images=(PluginCommandActionImage(source={str(png_path)!r}, label='Flowchart', mime_type='image/png'),),\n"
        "    )\n",
        encoding="utf-8",
    )

    mermaid_reply = (
        "Diagram below:\n\n```mermaid title={Pipeline}\nflowchart LR\n  User --> Agent\n```"
    )

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    live_disp = LiveDisplay(store=store, reducer=reducer)

    class _DummyAgent:
        def __init__(self) -> None:
            self.name = "agent"
            self.config = None
            self.llm = None
            self.display = live_disp
            self.usage_accumulator = None
            self.message_history = [
                PromptMessageExtended(role="user", content=[TextContent(type="text", text="draw")]),
                PromptMessageExtended(
                    role="assistant", content=[TextContent(type="text", text=mermaid_reply)]
                ),
            ]

    agent_app = AgentApp(
        cast("Any", {"agent": _DummyAgent()}),
        plugin_post_user_turn=(
            PluginPostUserTurnSpec(
                plugin_name="mermaid-render",
                handler=f"{plugin_mod}:render_post_turn",
            ),
        ),
    )

    reducer.begin_turn("draw", agent_name="agent")
    reducer.finalize_prose(mermaid_reply, agent_name="agent")
    live_disp.show_mermaid_diagrams_from_message_text(mermaid_reply)
    await agent_app._show_plugin_post_user_turn("agent", {})
    reducer.end_turn(exit_code=0)

    turn_items = store.turns[0].items
    img_items = [it for it in turn_items if isinstance(it, ImageBlockItem)]
    assert len(img_items) == 1
    assert img_items[0].caption == "Flowchart"

    from fast_agent.ui.live.model import PluginPostTurnItem, TurnReceiptItem
    from fast_agent.ui.live.renderers import render_plugin_post_turn_lines

    rich_items = [
        it for it in turn_items if isinstance(it, AssistantProseItem) and it.rich_text is not None
    ]
    # 1) Built-in Mermaid playground link remains an AssistantProseItem
    assert len(rich_items) == 1
    assert rich_items[0].rich_text is not None
    playground_ansi = render_text_ansi16(rich_items[0].rich_text)
    assert "mermaidchart.com/play#pako:" in playground_ansi
    assert "1 - Pipeline" in rich_items[0].rich_text.plain

    # 2) Post-turn plugin output is a non-prose PluginPostTurnItem rendered after TurnReceiptItem
    plugin_items = [it for it in turn_items if isinstance(it, PluginPostTurnItem)]
    receipt_items = [it for it in turn_items if isinstance(it, TurnReceiptItem)]
    assert len(plugin_items) == 1
    assert len(receipt_items) == 1
    assert turn_items.index(plugin_items[0]) > turn_items.index(receipt_items[0])
    rendered_plugin = render_plugin_post_turn_lines(plugin_items[0], cols=120, no_color=False)
    assert rendered_plugin
    plugin_link_ansi = "\n".join(render_text_ansi16(line) for line in rendered_plugin)
    plugin_plain = "\n".join(line.plain for line in rendered_plugin)
    assert html_path.as_uri() in plugin_link_ansi
    assert "[link=" not in plugin_plain
    assert "Open in browser" in plugin_plain

    wb = WorkbenchApp(store=store)
    async with wb.run_test(size=(100, 35)) as pilot:
        await pilot.pause()
        assert len(wb.query(".live-image-view")) == 1


@pytest.mark.asyncio
async def test_live_plugin_slash_command_renders_images_and_markup_without_sessions(
    tmp_path: Path,
) -> None:
    """Plugin slash commands (e.g. `/mermaid test`) must work without a SessionManager and mount images + links."""
    png_path = tmp_path / "cmd_diagram.png"
    png_path.write_bytes(_sample_png_bytes((300, 150)))
    plugin_mod = tmp_path / "cmd_mermaid.py"
    plugin_mod.write_text(
        "from fast_agent.command_actions import PluginCommandActionImage, PluginCommandActionResult\n"
        "async def run_cmd(ctx):\n"
        "    return PluginCommandActionResult(\n"
        "        message='[dim]1. Test: [/dim][link=https://example.com/view][cyan]Open in browser[/cyan][/link]',\n"
        f"        images=[PluginCommandActionImage(source={str(png_path)!r}, label='Test Diagram', mime_type='image/png')],\n"
        "    )\n",
        encoding="utf-8",
    )

    class _DummyAgent:
        def __init__(self) -> None:
            self.name = "agent"
            self.config = None
            self.message_history: list[PromptMessageExtended] = []

    dummy_agent = _DummyAgent()

    class _DummyProvider:
        def __init__(self) -> None:
            self.plugin_commands = {
                "mermaid": PluginCommandActionSpec(
                    name="mermaid",
                    description="Render Mermaid",
                    handler=f"{plugin_mod}:run_cmd",
                )
            }
            self.plugin_command_base_path = tmp_path
            self.user_turn_usage = ()

        def _agent(self, _name: str) -> object:
            return dummy_agent

        def get_agent(self, _name: str) -> object:
            return dummy_agent

        def agent_names(self) -> list[str]:
            return ["agent"]

        async def attach_mcp_server(self, *_a: object, **_k: object) -> None:
            return None

        async def detach_mcp_server(self, *_a: object, **_k: object) -> None:
            return None

        def list_attached_mcp_servers(self, *_a: object, **_k: object) -> list[str]:
            return []

        def list_configured_detached_mcp_servers(self, *_a: object, **_k: object) -> list[str]:
            return []

    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    cmd_io = LiveCommandIO(store=store, agent_name="agent")
    out = await dispatch_live_slash_command(
        "/mermaid test",
        prompt_provider=_DummyProvider(),
        current_agent="agent",
        available_agents=["agent"],
        io=cmd_io,
        session_manager=None,
        store=store,
        reducer=reducer,
    )
    assert out.handled is True
    assert not store.pre_turn_notices

    all_items = [it for t in store.turns for it in t.items]
    imgs = [it for it in all_items if isinstance(it, ImageBlockItem)]
    prose = [it for it in all_items if isinstance(it, AssistantProseItem)]
    assert len(imgs) == 1
    assert len(prose) == 1
    assert prose[0].rich_text is not None
    assert "[link=" not in prose[0].rich_text.plain
    assert "https://example.com/view" in render_text_ansi16(prose[0].rich_text)


def test_plugin_chart_split_cells_preserve_only_ansi16_backgrounds() -> None:
    markup = "[blue on red]▄[/][yellow on bright_cyan]▉[/][green on #123456]▌[/][on color(200)]▍[/]"
    chart = render_trusted_markup_ansi16(markup, no_color=False)
    assert render_text_ansi16(chart) == ("\x1b[34;41m▄\x1b[0m\x1b[33;106m▉\x1b[0m\x1b[32m▌\x1b[0m▍")
    plain = render_trusted_markup_ansi16(markup, no_color=True)
    assert render_text_ansi16(plain) == "▄▉▌▍"


def test_live_display_preserves_multiline_citations_with_clickable_urls() -> None:
    """Multi-line citation status messages must render at column 0 with auto-linked URLs."""
    store = SessionActivityStore()
    reducer = ActivityReducer(store)
    display = LiveDisplay(store=store, reducer=reducer)

    reducer.begin_turn("search", agent_name="agent")
    citations = Text("\n\nSources\n [1] Fast Agent Docs — https://fast-agent.ai/docs\n")
    display.show_status_message(citations)
    reducer.end_turn(exit_code=0)

    rich_items = [
        it
        for it in store.turns[0].items
        if isinstance(it, AssistantProseItem) and it.rich_text is not None
    ]
    assert len(rich_items) == 1
    rich_text = rich_items[0].rich_text
    assert rich_text is not None
    ansi = render_text_ansi16(rich_text)
    assert "Sources" in rich_text.plain
    assert "https://fast-agent.ai/docs\x1b\\" in ansi


def test_hydrate_from_history_restores_remote_markdown_image_ptc_calls_and_strips_tool_sources(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Session resume hydration restores remote Markdown images, PTC inner calls, and clean user prompts."""
    import base64 as _b64
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from mcp.types import (
        CallToolRequest,
        CallToolRequestParams,
        CallToolResult,
        ImageContent,
        TextContent,
    )

    from fast_agent.config import get_settings
    from fast_agent.constants import FAST_AGENT_PTC_CALLS, FAST_AGENT_TOOL_TIMING
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.ptc.catalog import TOOL_SOURCES_FINGERPRINT_META
    from fast_agent.ui.live.model import SandboxCellItem, UserPromptItem

    png_bytes = _sample_png_bytes((64, 64))

    class _ImgHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.endswith("/kitten.png"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(png_bytes)))
                self.end_headers()
                self.wfile.write(png_bytes)
                return
            self.send_response(404)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(b"<html>not found</html>")

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _ImgHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        cfg = get_settings()
        monkeypatch.setattr(cfg.logger.terminal_images, "enabled", True)
        monkeypatch.setattr(cfg.logger.terminal_images, "backend", "kitty")
        monkeypatch.setattr(cfg.logger.terminal_images, "render_assistant", True)

        kitten_url = f"http://127.0.0.1:{port}/kitten.png"
        missing_url = f"http://127.0.0.1:{port}/missing.png"

        user_msg = PromptMessageExtended(
            role="user",
            content=[
                TextContent(type="text", text="can you use a space to draw a picture of a kitten"),
                TextContent(
                    type="text",
                    text="<fastagent:tool-sources>\nSearchable tool sources in exec_sandbox\n</fastagent:tool-sources>",
                    _meta={TOOL_SOURCES_FINGERPRINT_META: "abc123"},
                ),
            ],
        )
        asst_step = PromptMessageExtended(
            role="assistant",
            content=[
                TextContent(type="text", text="I'll look for a Space that can draw a kitten.")
            ],
            tool_calls={
                "call_sbx_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="exec_sandbox",
                        arguments={
                            "code": "r = await huggingface_co__hf_space_invoke(prompt='kitten')"
                        },
                    ),
                )
            },
        )
        sbx_result = CallToolResult(
            content=[
                TextContent(type="text", text="Script completed in 11.04s (1 call)\nOutput:\nok")
            ],
            is_error=False,
            _meta={
                FAST_AGENT_PTC_CALLS: [
                    {
                        "id": "call_sbx_1::ptc-1",
                        "tool": "huggingface_co__hf_space_invoke",
                        "arguments": {"prompt": "kitten"},
                        "is_error": False,
                        "status": "completed",
                        "timing_ms": 10938.5,
                    }
                ]
            },
        )
        user_tool_res = PromptMessageExtended(
            role="user",
            content=[],
            tool_results={"call_sbx_1": sbx_result},
            channels={
                FAST_AGENT_TOOL_TIMING: [
                    TextContent(type="text", text='{"call_sbx_1": {"timing_ms": 11040.0}}')
                ]
            },
        )
        asst_final = PromptMessageExtended(
            role="assistant",
            content=[
                TextContent(
                    type="text",
                    text=(
                        "Here is your watercolor kitten:\n\n"
                        f"![Watercolor kitten]({kitten_url})\n"
                        f"![Broken]({missing_url})"
                    ),
                )
            ],
        )

        store = SessionActivityStore()
        reducer = ActivityReducer(store)
        reducer.hydrate_from_history(
            [user_msg, asst_step, user_tool_res, asst_final],
            agent_name="agent",
        )

        assert len(store.turns) == 1
        items = store.turns[0].items

        # 1. User prompt stripped <fastagent:tool-sources>
        user_items = [it for it in items if isinstance(it, UserPromptItem)]
        assert len(user_items) == 1
        assert user_items[0].text == "can you use a space to draw a picture of a kitten"
        assert "fastagent:tool-sources" not in user_items[0].text

        # 2. Narration prose precedes sandbox cell chronologically
        first_prose_idx = next(
            i for i, it in enumerate(items) if isinstance(it, AssistantProseItem)
        )
        sbx_idx = next(i for i, it in enumerate(items) if isinstance(it, SandboxCellItem))
        assert first_prose_idx < sbx_idx

        # 3. Sandbox cell restored inner PTC calls and timing
        sbx = items[sbx_idx]
        assert isinstance(sbx, SandboxCellItem)
        assert sbx.call_count == 1
        assert sbx.calls[0].server_name == "huggingface_co"
        assert sbx.calls[0].tool_name == "hf_space_invoke"
        assert sbx.calls[0].duration_s is not None and sbx.calls[0].duration_s > 10.0

        # 4. Remote Markdown kitten PNG fetched & mounted once (404 HTML ignored)
        imgs = [it for it in items if isinstance(it, ImageBlockItem)]
        assert len(imgs) == 1
        assert imgs[0].data == png_bytes
        assert imgs[0].uri == kitten_url

        # 5. Live deduplication: if MCP tool already emitted same PNG bytes, Markdown URL does not duplicate
        store2 = SessionActivityStore()
        reducer2 = ActivityReducer(store2)
        direct_img_res = CallToolResult(
            content=[
                ImageContent(
                    type="image",
                    data=_b64.b64encode(png_bytes).decode("ascii"),
                    mime_type="image/png",
                )
            ],
            is_error=False,
        )
        reducer2.hydrate_from_history(
            [
                PromptMessageExtended(role="user", content=[TextContent(type="text", text="draw")]),
                PromptMessageExtended(
                    role="assistant",
                    content=[],
                    tool_calls={
                        "c1": CallToolRequest(
                            method="tools/call",
                            params=CallToolRequestParams(name="draw_cat", arguments={}),
                        )
                    },
                ),
                PromptMessageExtended(role="user", content=[], tool_results={"c1": direct_img_res}),
                asst_final,
            ],
            agent_name="agent",
        )
        imgs2 = [it for it in store2.turns[0].items if isinstance(it, ImageBlockItem)]
        assert len(imgs2) == 1

        # 6. Re-hydrating on same reducer bumps turn epoch cleanly
        store.turns.clear()
        reducer.hydrate_from_history([user_msg, asst_final], agent_name="agent")
        assert len(store.turns) == 1
        assert store.turns[0].turn_id == "turn-1-1"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_live_history_overview_turn_review_and_verbatim_markdown() -> None:
    """/history, /history review, and /markdown produce structured, clean output without blank bullets or raw XML."""
    from mcp.types import CallToolRequest, CallToolRequestParams, CallToolResult, TextContent

    from fast_agent.commands.results import CommandMessage
    from fast_agent.constants import FAST_AGENT_PTC_CALLS, FAST_AGENT_TOOL_TIMING
    from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
    from fast_agent.ptc.catalog import TOOL_SOURCES_FINGERPRINT_META
    from fast_agent.ui.live.command_io import LiveCommandIO
    from fast_agent.ui.live.renderers import _render_markdown_prose_text

    history = [
        PromptMessageExtended(
            role="user",
            content=[
                TextContent(type="text", text="draw a kitten"),
                TextContent(
                    type="text",
                    text="<fastagent:tool-sources>internal</fastagent:tool-sources>",
                    _meta={TOOL_SOURCES_FINGERPRINT_META: "fp1"},
                ),
            ],
        ),
        PromptMessageExtended(
            role="assistant",
            content=[TextContent(type="text", text="Searching spaces.")],
            tool_calls={
                "c1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="exec_sandbox",
                        arguments={"code": "print(await search_tools(query='image'))"},
                    ),
                )
            },
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "c1": CallToolResult(
                    content=[
                        TextContent(
                            type="text", text="Script completed in 0.3s (1 call)\nOutput:\nfound 3"
                        )
                    ],
                    is_error=False,
                    _meta={
                        FAST_AGENT_PTC_CALLS: [
                            {
                                "id": "c1::ptc-1",
                                "tool": "huggingface_co__hf_spaces_search",
                                "timing_ms": 220.0,
                                "is_error": False,
                            }
                        ]
                    },
                )
            },
            channels={
                FAST_AGENT_TOOL_TIMING: [
                    TextContent(type="text", text='{"c1": {"timing_ms": 300.0}}')
                ]
            },
        ),
        PromptMessageExtended(
            role="assistant",
            content=[
                TextContent(
                    type="text",
                    text="Done via [Krea Space](https://huggingface.co/spaces/example).\n\n![Kitten](https://example.com/cat.png)",
                )
            ],
        ),
    ]

    store = SessionActivityStore()
    io = LiveCommandIO(store=store, agent_name="agent")

    await io.display_history_overview("agent", history)
    ov_item = store.turns[-1].items[-1]
    assert isinstance(ov_item, AssistantProseItem)
    assert "1 turn" in ov_item.markdown_text
    assert "1 sandbox call" in ov_item.markdown_text
    assert "draw a kitten" in ov_item.markdown_text
    assert "fastagent:tool-sources" not in ov_item.markdown_text

    await io.display_history_turn("agent", history, turn_index=1, total_turns=1)
    rev_item = store.turns[-1].items[-1]
    assert isinstance(rev_item, AssistantProseItem)
    assert "fastagent:tool-sources" not in rev_item.markdown_text
    assert "- **user**: \n" not in rev_item.markdown_text
    assert "Step 1 · `python (sandbox)`" in rev_item.markdown_text
    assert "huggingface_co.hf_spaces_search" in rev_item.markdown_text
    assert "draw a kitten" in rev_item.markdown_text

    # Verbatim (/markdown) wraps raw markdown in a code fence so [label](url) stays literal
    raw_md = "Link [Krea](https://example.com) and ![Cat](https://example.com/cat.png)"
    await io.emit(CommandMessage(text=raw_md, title="Last Assistant Response", verbatim=True))
    verb_item = store.turns[-1].items[-1]
    assert isinstance(verb_item, AssistantProseItem)
    segments = split_markdown_fences(verb_item.markdown_text)
    code_segs = [seg for seg in segments if seg.kind == "fence"]
    assert len(code_segs) == 1
    assert code_segs[0].language == "markdown"
    assert "[Krea](https://example.com)" in code_segs[0].text
    assert "![Cat](https://example.com/cat.png)" in code_segs[0].text
    assert len(verb_item.code_fences) == 1

    # Unstyled Rich Text with render_markdown=True renders as Markdown (clickable label, not raw brackets)
    await io.emit(CommandMessage(text=Text(raw_md), title="Preview", render_markdown=True))
    md_item = store.turns[-1].items[-1]
    assert isinstance(md_item, AssistantProseItem)
    assert md_item.rich_text is None
    rendered_md = _render_markdown_prose_text(md_item.markdown_text, cols=100).plain
    assert "[Krea](" not in rendered_md
    assert "Krea" in rendered_md


@pytest.mark.asyncio
async def test_sandbox_child_call_tree_uses_rounded_closing_branch_in_workbench_and_stream() -> (
    None
):
    """Sandbox child calls must close with `╰─` unless a `╰─ stdout` branch follows below."""
    from fast_agent.ui.live.widgets import ChromeStatic, SandboxCellWidget

    # Case 1: Calm fullscreen folds stdout when a result follows; scrollback shows both.
    store1 = SessionActivityStore()
    red1 = ActivityReducer(store1)
    red1.begin_turn("draw", agent_name="agent")
    red1.start_sandbox_cell(
        "sbx-1", "res = await hf_co__hf_space_invoke()\nres", agent_name="agent"
    )
    red1.start_sandbox_child_call(
        "sbx-1::ptc-1",
        "hf_space_invoke",
        {"prompt": "cat"},
        server_name="hf_co",
        parent_tool_use_id="sbx-1",
    )
    red1.finish_sandbox_child_call("sbx-1::ptc-1", duration_ms=11700.0)
    red1.finish_sandbox_cell(
        "sbx-1",
        result_text="Script completed in 11.7s (1 call)\nOutput:\n{\"ok\": true}\nResult:\n{'url': 'https://example.com/cat.png'}",
        is_error=False,
    )
    red1.end_turn(exit_code=0)

    app1 = WorkbenchApp(store=store1)
    app1.disclosure = "calm"
    async with app1.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        cell_w = app1.query_one(SandboxCellWidget)
        calls_txt = str(cell_w.query_one("#sbx-calls", ChromeStatic).render())
        assert "╰─ hf_co.hf_space_invoke" in calls_txt
        assert "├─ hf_co.hf_space_invoke" not in calls_txt

    buf1 = io.StringIO()
    PrimaryStreamRenderer(buf1, cols=100, rows=30, no_color=True, disclosure="calm").render(store1)
    assert "├─ #1 hf_co.hf_space_invoke" in buf1.getvalue()
    assert '╰─ stdout  {"ok": true}' in buf1.getvalue()
    assert "result  {'url': 'https://example.com/cat.png'}" in buf1.getvalue()

    # Case 2: Call followed by a visible `╰─ stdout` row -> call uses `├─`, stdout closes with `╰─`
    store2 = SessionActivityStore()
    red2 = ActivityReducer(store2)
    red2.begin_turn("list", agent_name="agent")
    red2.start_sandbox_cell("sbx-2", "print(await search_tools(query='x'))", agent_name="agent")
    red2.start_sandbox_child_call(
        "sbx-2::ptc-1", "search_tools", {"query": "x"}, parent_tool_use_id="sbx-2"
    )
    red2.finish_sandbox_child_call("sbx-2::ptc-1", duration_ms=200.0)
    long_out = "\n".join(f"line {i}: " + ("x" * 60) for i in range(6))
    red2.finish_sandbox_cell(
        "sbx-2",
        result_text=f"Script completed in 0.2s (1 call)\nOutput:\n{long_out}",
        is_error=False,
    )
    red2.end_turn(exit_code=0)

    app2 = WorkbenchApp(store=store2)
    app2.disclosure = "calm"
    async with app2.run_test(size=(100, 30)) as pilot:
        await pilot.pause()
        cell_w2 = app2.query_one(SandboxCellWidget)
        calls_txt2 = str(cell_w2.query_one("#sbx-calls", ChromeStatic).render())
        stdout_lbl2 = str(cell_w2.query_one("#sbx-stdout-lbl", ChromeStatic).render())
        assert "├─ search_tools" in calls_txt2
        assert "╰─ ▸ stdout" in stdout_lbl2


def test_streaming_markdown_table_partial_hyperlink_does_not_expand_columns() -> None:
    """An unclosed `[label](https://...` in a streaming table row renders its label without snapping column widths."""
    from fast_agent.ui.live.markdown import _render_markdown_prose_text

    partial = (
        "| # | Model | Task |\n"
        "|---|-------|------|\n"
        "| 1 | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | vlm |\n"
        "| 2 | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GG"
    )
    complete = (
        "| # | Model | Task |\n"
        "|---|-------|------|\n"
        "| 1 | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | vlm |\n"
        "| 2 | [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | vlm |"
    )

    streaming_out = _render_markdown_prose_text(partial, cols=100, no_color=False, streaming=True)
    final_out = _render_markdown_prose_text(complete, cols=100, no_color=False, streaming=False)

    assert "https://huggingface.co" not in streaming_out.plain
    assert "unsloth/Qwen4-35B-A3B-GGUF" in streaming_out.plain

    # Separator rule column widths match between mid-link streaming and finalized link
    streaming_sep = streaming_out.plain.splitlines()[1]
    final_sep = final_out.plain.splitlines()[1]
    assert streaming_sep == final_sep

    # Finalized (non-streaming) text still preserves literal unclosed brackets/parens
    literal_out = _render_markdown_prose_text(partial, cols=100, no_color=True, streaming=False)
    assert "https://huggingface.co/unsloth/Qwen4-35B-A3B-GG" in literal_out.plain
