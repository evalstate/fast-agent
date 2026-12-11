"""Choosing image generation at runtime (``/image-gen``): options, toggling, resume, display."""

from __future__ import annotations

import base64
from io import BytesIO
from typing import TYPE_CHECKING, Any

import httpx
import pytest
import pytest_asyncio
from mcp_types import ImageContent, TextContent
from PIL import Image

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ImageGenSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ProviderKeyError
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.tool_result_metadata import get_tool_result_media_preview
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.session.snapshot import SessionAgentSnapshot
from fast_agent.tools import image_gen
from fast_agent.tools.image_gen import (
    GENERATE_IMAGE_TOOL_NAME,
    KNOWN_IMAGE_GEN_MODELS,
    ImageGenRuntime,
    image_gen_model_options,
    resolve_image_gen_model,
)
from fast_agent.ui.terminal_images import extract_image_render_items

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


def _only_credentials(monkeypatch: pytest.MonkeyPatch, *backends: str) -> None:
    """Make exactly ``backends`` authenticated."""

    def endpoint(resolved: image_gen.ResolvedImageGenModel, _settings: Any) -> tuple[str, dict]:
        if resolved.backend not in backends:
            raise ProviderKeyError(f"{resolved.backend} credentials are missing.", "log in")
        return "https://x", {}

    monkeypatch.setattr(image_gen, "_resolve_backend_endpoint", endpoint)
    monkeypatch.setattr(
        image_gen, "_has_codex_credentials", lambda _s: "codexresponses" in backends
    )
    monkeypatch.setattr(image_gen, "_has_openai_api_key", lambda _s: "openai" in backends)
    monkeypatch.setattr(image_gen, "_has_xai_credentials", lambda _s: "xai" in backends)
    monkeypatch.setattr(image_gen, "_has_google_api_key", lambda _s: "google" in backends)


def test_options_list_auto_then_known_models_with_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _only_credentials(monkeypatch, "xai")

    options = image_gen_model_options(settings=Settings(), main_provider=Provider.ANTHROPIC)

    assert [o.spec for o in options] == ["auto", *KNOWN_IMAGE_GEN_MODELS]
    auto = options[0]
    assert auto.is_auto and auto.available
    assert auto.resolved is not None and auto.resolved.spec == "xai.grok-imagine-image-2.0"
    by_spec = {o.spec: o for o in options}
    assert by_spec["xai.grok-imagine-image-2.0"].available
    google = by_spec["google.gemini-nano-banana-3"]
    assert not google.available
    assert google.error == "google credentials are missing." and google.hint == "log in"
    assert google.resolved is not None  # capabilities are still known


def test_auto_option_reports_missing_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    _only_credentials(monkeypatch)

    auto = image_gen_model_options(settings=Settings(), main_provider=Provider.ANTHROPIC)[0]

    assert not auto.available and auto.resolved is None
    assert auto.error == "No image generation credentials found."


@pytest_asyncio.fixture
async def agent(tmp_path: Path) -> AsyncIterator[McpAgent]:
    agent = McpAgent(
        AgentConfig("artist", instruction="draw", skills=[], servers=[], cwd=tmp_path),
        context=Context(config=Settings(), server_registry=ServerRegistry()),
    )
    await agent.initialize()
    await agent.attach_llm(ModelFactory.create_factory("passthrough"))
    try:
        yield agent
    finally:
        await agent.shutdown()


async def _tool_names(agent: McpAgent) -> set[str]:
    return {tool.name for tool in (await agent.list_tools()).tools}


@pytest.mark.asyncio
async def test_set_image_gen_adds_and_removes_the_tools(
    agent: McpAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    _only_credentials(monkeypatch, "xai", "google")
    assert agent.image_gen_model is None
    assert not {"generate_image", "edit_image"} & await _tool_names(agent)

    resolved = agent.set_image_gen("google")
    assert resolved is not None and resolved.spec == "google.gemini-nano-banana-3"
    assert agent.image_gen_model == "google.gemini-nano-banana-3"
    assert {"generate_image", "edit_image"} <= await _tool_names(agent)

    agent.set_image_gen(None)
    assert agent.image_gen_model is None
    assert agent.image_gen_override == "off"
    assert not {"generate_image", "edit_image"} & await _tool_names(agent)


@pytest.mark.asyncio
async def test_auto_is_pinned_so_a_model_switch_keeps_the_backend(
    agent: McpAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    _only_credentials(monkeypatch, "xai", "openai")

    agent.set_image_gen("auto")
    pinned = agent.image_gen_model
    assert pinned is not None and agent.image_gen_override == pinned

    # Re-attaching the model re-resolves from the agent config: the pinned spec, not auto.
    agent._configure_image_gen_runtime(agent.llm)
    assert agent.image_gen_model == pinned


@pytest.mark.asyncio
async def test_failed_selection_keeps_the_current_model(
    agent: McpAgent, monkeypatch: pytest.MonkeyPatch
) -> None:
    _only_credentials(monkeypatch, "xai")
    agent.set_image_gen("xai")

    with pytest.raises(ProviderKeyError):
        agent.set_image_gen("google.gemini-nano-banana-3")
    with pytest.raises(ValueError, match="Unrecognized image generation model"):
        agent.set_image_gen("not-an-image-model")

    assert agent.image_gen_model == "xai.grok-imagine-image-2.0"
    assert {"generate_image", "edit_image"} <= await _tool_names(agent)


@pytest.mark.asyncio
async def test_runtime_choice_is_saved_and_restored(
    agent: McpAgent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fast_agent.session.hydrator import SessionHydrator

    _only_credentials(monkeypatch, "xai")
    agent.set_image_gen("xai")
    assert agent.image_gen_override == "xai"  # explicit specs are kept as typed

    restored = McpAgent(
        AgentConfig("artist", instruction="draw", skills=[], servers=[], cwd=tmp_path),
        context=Context(config=Settings(), server_registry=ServerRegistry()),
    )
    await restored.initialize()
    await restored.attach_llm(ModelFactory.create_factory("passthrough"))
    try:
        warnings: list[Any] = []
        SessionHydrator._restore_image_gen(
            restored,
            "artist",
            SessionAgentSnapshot(image_gen=agent.image_gen_override),
            warnings,
        )
        assert restored.image_gen_model == "xai.grok-imagine-image-2.0"
        assert warnings == []

        # Credentials gone on resume: a warning, not a failure.
        _only_credentials(monkeypatch)
        SessionHydrator._restore_image_gen(
            restored, "artist", SessionAgentSnapshot(image_gen="google"), warnings
        )
        assert [w.code for w in warnings] == ["image-gen-restore-failed"]
    finally:
        await restored.shutdown()


def _png(size: tuple[int, int] = (32, 24)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, (200, 40, 40)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.asyncio
@pytest.mark.parametrize("vision", [True, False])
async def test_generated_image_displays_with_its_saved_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, vision: bool
) -> None:
    b64 = base64.b64encode(_png()).decode("ascii")
    transport = httpx.MockTransport(
        lambda _r: httpx.Response(200, json={"data": [{"b64_json": b64}]})
    )
    real_client = httpx.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(image_gen.httpx, "AsyncClient", mock_client)
    monkeypatch.setattr(image_gen, "_resolve_backend_endpoint", lambda *_a: ("https://x", {}))
    settings = Settings(image_gen=ImageGenSettings(output_dir=str(tmp_path / "out")))
    runtime = ImageGenRuntime(
        resolve_image_gen_model("openai.gpt-image-2.6-flare", settings=settings),
        settings=settings,
        working_dir=tmp_path,
        supports_vision=lambda: vision,
    )

    result = await runtime.call_tool(GENERATE_IMAGE_TOOL_NAME, {"prompt": "Red square"})

    saved = tmp_path / "out"
    [path] = list(saved.iterdir())
    blocks = result.content if vision else get_tool_result_media_preview(result)
    assert blocks is not None
    [item] = extract_image_render_items(blocks)
    assert item.artifact.uri == path.resolve().as_uri()
    assert item.artifact.label == f"out/{path.name} (32x24 png)"
    # The "Saved …" summary accompanies the image whether or not the model sees it.
    assert any(m.startswith(f"Saved out/{path.name}") for m in item.metadata)
    if not vision:
        assert all(isinstance(block, TextContent) for block in result.content)
    else:
        assert isinstance(result.content[0], ImageContent)
