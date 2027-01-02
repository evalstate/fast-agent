"""Startup picker commits a runnable model without persisting temporary aliases."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.cli.runtime.model_bootstrap import (
    persist_model_picker_last_used_selection,
    select_model_from_picker,
)
from fast_agent.cli.runtime.run_request import AgentRunRequest
from fast_agent.config import Settings
from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    ModelOverlayManifest,
    register_ephemeral_model_overlay,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_picker_sheet import ModelPickerOutcome
from fast_agent.ui.model_picker_state import StartupSession
from fast_agent.ui.model_recents import load_recents

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.session.snapshot import SessionSnapshot


def _request(config: Path, home: Path) -> AgentRunRequest:
    return AgentRunRequest(
        name="agent",
        instruction=None,
        config_path=str(config),
        server_list=None,
        agent_cards=None,
        card_tools=None,
        model=None,
        message=None,
        prompt_file=None,
        result_file=None,
        resume=None,
        startup_mcp_servers=None,
        mcp_startup_notices=(),
        agent_name=None,
        target_agent_name=None,
        skills_directory=None,
        home=home,
        no_home=False,
        shell_runtime=False,
        no_shell=False,
        mode="interactive",
        transport="http",
        host="127.0.0.1",
        port=8000,
        tool_description=None,
        tool_name_template=None,
        instance_scope="shared",
        permissions_enabled=True,
        reload=False,
        watch=False,
        force_model_picker=True,
        live=True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("spec", "expected_recents"),
    [("haiku45?context_window=4096", ("haiku45?context_window=4096",)), ("generic.custom", ())],
)
async def test_startup_passes_exact_selection_and_records_only_durable_specs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, spec: str, expected_recents: tuple[str, ...]
) -> None:
    home = tmp_path / "home"
    home.mkdir()
    config = tmp_path / "fast-agent.yaml"
    config.write_text("default_model: playback\n", encoding="utf-8")
    monkeypatch.setenv("TERM", "xterm-256color")

    async def choose(**kwargs: object) -> ModelPickerOutcome:
        assert kwargs["recents_path"] == home
        assert not load_recents(home)
        return ModelPickerOutcome(
            provider="generic",
            selected_model=spec,
        )

    monkeypatch.setattr("fast_agent.ui.model_picker.run_startup_model_picker", choose)
    chosen = await select_model_from_picker(_request(config, home), config_payload={})
    assert chosen == spec
    assert load_recents(home) == expected_recents


def test_temporary_model_does_not_replace_last_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "fast-agent.yaml"
    original = "model_references:\n  system:\n    last_used: haiku45\n"
    config.write_text(original, encoding="utf-8")
    request = _request(config, tmp_path)
    monkeypatch.setattr("fast_agent.llm.model_overlays._EPHEMERAL_MODEL_OVERLAYS", {})
    register_ephemeral_model_overlay(
        LoadedModelOverlay(
            manifest=ModelOverlayManifest(
                name="temporary-model",
                provider=Provider.GENERIC,
                model="local-model",
            ),
            manifest_path=tmp_path / "runtime" / "overlay.yaml",
        )
    )

    assert not persist_model_picker_last_used_selection(
        request, settings=Settings(), model_spec="temporary-model?context_window=4096"
    )
    assert config.read_text(encoding="utf-8") == original


@pytest.mark.asyncio
async def test_startup_resume_skips_missing_temporary_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.agents.agent_types import AgentConfig
    from fast_agent.agents.tool_agent import ToolAgent
    from fast_agent.mcp.prompt import Prompt
    from fast_agent.session.session_manager import SessionManager
    from fast_agent.session.snapshot import SessionModelOverlayRef

    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setattr("fast_agent.llm.model_overlays._EPHEMERAL_MODEL_OVERLAYS", {})
    config = tmp_path / "fast-agent.yaml"
    config.write_text("default_model: playback\n", encoding="utf-8")
    manager = SessionManager(home_override=tmp_path)
    agent = ToolAgent(AgentConfig("agent"))
    agent.load_message_history([Prompt.user("saved context")])

    async def seed(
        session_id: str, model_spec: str, overlay: SessionModelOverlayRef | None = None
    ) -> None:
        session = manager.create_session_with_id(session_id)
        await session.save_history(agent, checkpoint=True)

        def update(snapshot: SessionSnapshot) -> None:
            saved = snapshot.continuation.agents["agent"]
            saved.model_spec = model_spec
            if overlay is not None:
                saved.model_overlay_refs = [overlay]

        session.patch_snapshot(update)

    try:
        await seed("session-durable", "haiku45")
        await seed(
            "session-newer-temp",
            "vllm-temporary?context_window=4096",
            SessionModelOverlayRef(ref=str(tmp_path / "<model-url>")),
        )
    finally:
        manager.close()
        await agent.shutdown()

    async def choose(**kwargs: Any) -> StartupSession:
        previous = kwargs["load_session"]()
        assert previous.session_id == "session-durable"
        assert previous.model_spec == "haiku45"
        assert kwargs["load_sessions"]() == (previous,)
        return previous

    monkeypatch.setattr("fast_agent.ui.model_picker.run_startup_model_picker", choose)
    choice = await select_model_from_picker(_request(config, tmp_path), config_payload={})
    assert isinstance(choice, StartupSession)
    assert choice.session_id == "session-durable"
    assert not load_recents(tmp_path)
