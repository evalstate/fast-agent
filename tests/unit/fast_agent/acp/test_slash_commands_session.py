from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock

import pytest

from fast_agent.acp.acp_aware_mixin import ACPCommand
from fast_agent.acp.command_io import ACPCommandIO
from fast_agent.acp.slash.handlers import session as session_slash_handlers
from fast_agent.command_actions import PluginCommandActionSpec
from fast_agent.commands.results import CommandOutcome
from fast_agent.commands.session_summaries import FULL_SESSION_USAGE
from fast_agent.commands.shared_command_intents import parse_session_command_intent
from fast_agent.mcp.helpers.content_helpers import text_content
from fast_agent.types import PromptMessageExtended
from tests.support.acp_slash import make_slash_handler

if TYPE_CHECKING:
    from pathlib import Path


class _DefaultSessionManager:
    current_session = None

    def list_sessions(self, *, include_empty: bool = True) -> list[object]:
        del include_empty
        return []


class _Agent:
    def __init__(self, session_manager: object | None = None) -> None:
        self.acp_commands: dict[str, ACPCommand] = {}
        self.config = SimpleNamespace(commands=None)
        self.context = SimpleNamespace(session_manager=session_manager or _DefaultSessionManager())


class _App:
    plugin_commands: dict[str, PluginCommandActionSpec] | None = None
    plugin_command_base_path: Path | None = None

    def _agent(self, _name: str):
        return _Agent()

    def visible_agent_names(self, *, force_include: str | None = None):
        del force_include
        return ["main"]

    def registered_agent_names(self):
        return ["main"]

    def registered_agents(self):
        return {"main": _Agent()}

    def resolve_target_agent_name(self, agent_name: str | None = None):
        return agent_name or "main"

    async def list_prompts(self, namespace: str | None, agent_name: str | None = None):
        del namespace, agent_name
        return {}


@pytest.mark.parametrize(
    "scope",
    ["workspace", "app"],
    ids=["uses_acp_session_cwd", "uses_app_session_store_when_configured"],
)
def test_render_session_list(tmp_path: Path, scope: str) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    list_calls: list[bool] = []

    class _Manager:
        current_session = None

        def list_sessions(self, *, include_empty: bool = True) -> list[object]:
            list_calls.append(include_empty)
            return []

    handler = make_slash_handler(_App(), _Agent(session_manager=_Manager()))
    handler._acp_context = cast(
        "Any",
        SimpleNamespace(
            session_cwd=str(workspace.resolve()),
            session_store_scope=scope,
            session_store_cwd=None,
        ),
    )

    output = session_slash_handlers.render_session_list(handler)

    assert "# sessions" in output
    assert list_calls == [False]


@pytest.mark.asyncio
async def test_handle_session_unknown_action_returns_diagnostic() -> None:
    handler = make_slash_handler(_App(), _Agent())

    output = await session_slash_handlers.handle_session(handler, "unknown-subcommand")

    assert "# session" in output
    assert "Unknown /session action: unknown-subcommand" in output
    assert FULL_SESSION_USAGE in output


@pytest.mark.asyncio
async def test_handle_session_blank_arguments_default_to_list() -> None:
    handler = make_slash_handler(_App(), _Agent())

    output = await session_slash_handlers.handle_session(handler, "   ")

    assert "# sessions" in output


@pytest.mark.asyncio
async def test_handle_session_new_uses_acp_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    agent = _Agent()
    calls: list[tuple[str, str | None, dict[str, str] | None]] = []

    class _Manager:
        def delete_session(self, name: str) -> bool:
            calls.append(("delete", name, None))
            return True

        def create_session_with_id(self, session_id: str, metadata: dict | None = None):
            calls.append(("create_with_id", session_id, metadata))
            title = (metadata or {}).get("title")
            return SimpleNamespace(
                session_id=session_id,
                snapshot=SimpleNamespace(
                    display_title=title,
                    metadata=SimpleNamespace(title=title, extras=metadata or {}),
                ),
            )

    agent.context.session_manager = _Manager()
    handler = make_slash_handler(_App(), agent, session_id="acp-session-1")

    output = await session_slash_handlers.handle_session_new(handler, "Fresh start")

    assert calls == [
        ("delete", "acp-session-1", None),
        ("create_with_id", "acp-session-1", {"title": "Fresh start"}),
    ]
    assert "Created session: Fresh start" in output


@pytest.mark.asyncio
async def test_format_outcome_includes_captured_history_overview() -> None:
    handler = make_slash_handler(_App(), _Agent())
    io = ACPCommandIO()
    await io.display_history_overview(
        "main",
        [
            PromptMessageExtended(role="user", content=[text_content("hello")]),
            PromptMessageExtended(role="assistant", content=[text_content("hi")]),
        ],
    )

    output = handler._format_outcome_as_markdown(
        CommandOutcome(),
        "# session resume",
        io=io,
    )

    assert "# session resume" in output
    assert "# conversation history" in output
    assert "Messages: 2 (user: 1, assistant: 1)" in output


@pytest.mark.asyncio
async def test_handle_session_export_leaves_agent_unset_for_latest_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    agent = _Agent()
    captured: dict[str, object | None] = {}

    async def fake_handle_session_export(
        ctx,
        *,
        target: str | None,
        agent_name: str | None,
        output_path: str | None,
        export_format: str = "codex",
        hf_url: str | None,
        hf_dataset: str | None,
        hf_dataset_path: str | None,
        privacy_filter: bool = False,
        privacy_filter_path: str | None = None,
        download_privacy_filter: bool = False,
        privacy_filter_device: str | None = None,
        privacy_filter_variant: str | None = None,
        show_redactions: bool = False,
        current_session_id: str | None = None,
        error: str | None = None,
    ) -> CommandOutcome:
        del (
            ctx,
            export_format,
            hf_url,
            privacy_filter,
            privacy_filter_path,
            download_privacy_filter,
            privacy_filter_device,
            privacy_filter_variant,
            show_redactions,
        )
        captured["target"] = target
        captured["agent_name"] = agent_name
        captured["output_path"] = output_path
        captured["hf_dataset"] = hf_dataset
        captured["hf_dataset_path"] = hf_dataset_path
        captured["current_session_id"] = current_session_id
        captured["error"] = error
        return CommandOutcome()

    monkeypatch.setattr(
        session_slash_handlers.session_export_handlers,
        "handle_session_export",
        fake_handle_session_export,
    )

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    class _Manager:
        current_session = SimpleNamespace(session_id="persisted-1")

    agent.context.session_manager = _Manager()

    handler = make_slash_handler(_App(), agent, session_id="persisted-1")
    handler._acp_context = cast(
        "Any",
        SimpleNamespace(
            session_cwd=str(workspace.resolve()),
            session_store_scope="workspace",
            session_store_cwd=None,
        ),
    )
    intent = parse_session_command_intent("export latest")

    await session_slash_handlers.handle_session_export(handler, intent)

    assert captured == {
        "target": "latest",
        "agent_name": None,
        "output_path": None,
        "hf_dataset": None,
        "hf_dataset_path": None,
        "current_session_id": "persisted-1",
        "error": None,
    }


@pytest.mark.asyncio
async def test_handle_session_export_defaults_agent_only_with_current_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    agent = _Agent()
    captured: dict[str, object | None] = {}

    async def fake_handle_session_export(
        ctx,
        *,
        target: str | None,
        agent_name: str | None,
        output_path: str | None,
        export_format: str = "codex",
        hf_url: str | None,
        hf_dataset: str | None,
        hf_dataset_path: str | None,
        privacy_filter: bool = False,
        privacy_filter_path: str | None = None,
        download_privacy_filter: bool = False,
        privacy_filter_device: str | None = None,
        privacy_filter_variant: str | None = None,
        show_redactions: bool = False,
        current_session_id: str | None = None,
        error: str | None = None,
    ) -> CommandOutcome:
        del (
            ctx,
            export_format,
            output_path,
            hf_url,
            hf_dataset,
            hf_dataset_path,
            privacy_filter,
            privacy_filter_path,
            download_privacy_filter,
            privacy_filter_device,
            privacy_filter_variant,
            show_redactions,
            error,
        )
        captured["target"] = target
        captured["agent_name"] = agent_name
        captured["current_session_id"] = current_session_id
        return CommandOutcome()

    monkeypatch.setattr(
        session_slash_handlers.session_export_handlers,
        "handle_session_export",
        fake_handle_session_export,
    )

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    class _Manager:
        current_session = SimpleNamespace(session_id="persisted-1")

    agent.context.session_manager = _Manager()

    handler = make_slash_handler(_App(), agent, session_id="persisted-1")
    handler._acp_context = cast(
        "Any",
        SimpleNamespace(
            session_cwd=str(workspace.resolve()),
            session_store_scope="workspace",
            session_store_cwd=None,
        ),
    )

    await session_slash_handlers.handle_session_export(
        handler, parse_session_command_intent("export")
    )

    assert captured == {
        "target": None,
        "agent_name": "main",
        "current_session_id": "persisted-1",
    }


@pytest.mark.asyncio
async def test_handle_session_export_uses_handler_session_when_manager_current_is_unset(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    agent = _Agent()
    captured: dict[str, object | None] = {}

    async def fake_handle_session_export(
        ctx,
        *,
        target: str | None,
        agent_name: str | None,
        output_path: str | None,
        export_format: str = "codex",
        hf_url: str | None,
        hf_dataset: str | None,
        hf_dataset_path: str | None,
        privacy_filter: bool = False,
        privacy_filter_path: str | None = None,
        download_privacy_filter: bool = False,
        privacy_filter_device: str | None = None,
        privacy_filter_variant: str | None = None,
        show_redactions: bool = False,
        current_session_id: str | None = None,
        error: str | None = None,
    ) -> CommandOutcome:
        del (
            ctx,
            export_format,
            output_path,
            hf_url,
            hf_dataset,
            hf_dataset_path,
            privacy_filter,
            privacy_filter_path,
            download_privacy_filter,
            privacy_filter_device,
            privacy_filter_variant,
            show_redactions,
            error,
        )
        captured["target"] = target
        captured["agent_name"] = agent_name
        captured["current_session_id"] = current_session_id
        return CommandOutcome()

    monkeypatch.setattr(
        session_slash_handlers.session_export_handlers,
        "handle_session_export",
        fake_handle_session_export,
    )

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    class _Manager:
        current_session = None

        def get_owned_session(self, name: str):
            del name
            return None

        def read_session(self, name: str):
            if name == "persisted-1":
                return SimpleNamespace(session_id="persisted-1")
            return None

    agent.context.session_manager = _Manager()

    handler = make_slash_handler(_App(), agent, session_id="persisted-1")
    handler._acp_context = cast(
        "Any",
        SimpleNamespace(
            session_cwd=str(workspace.resolve()),
            session_store_scope="workspace",
            session_store_cwd=None,
        ),
    )

    await session_slash_handlers.handle_session_export(
        handler,
        parse_session_command_intent("export"),
    )

    assert captured == {
        "target": None,
        "agent_name": "main",
        "current_session_id": "persisted-1",
    }


@pytest.mark.asyncio
async def test_handle_session_export_rejects_stale_manager_current_session(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    agent = _Agent()

    async def fail_handle_session_export(**kwargs) -> CommandOutcome:
        raise AssertionError(f"unexpected export handler call: {kwargs}")

    monkeypatch.setattr(
        session_slash_handlers.session_export_handlers,
        "handle_session_export",
        fail_handle_session_export,
    )

    workspace = tmp_path / "workspace"
    workspace.mkdir()

    class _Manager:
        current_session = SimpleNamespace(session_id="other-session")

        def get_owned_session(self, name: str):
            del name
            return None

        def read_session(self, name: str):
            del name
            return None

    agent.context.session_manager = _Manager()

    handler = make_slash_handler(_App(), agent, session_id="new-session")
    handler._acp_context = cast(
        "Any",
        SimpleNamespace(
            session_cwd=str(workspace.resolve()),
            session_store_scope="workspace",
            session_store_cwd=None,
        ),
    )

    output = await session_slash_handlers.handle_session_export(
        handler,
        parse_session_command_intent("export"),
    )

    assert "No active session to export." in output


@pytest.mark.asyncio
async def test_acp_rename_alias_sets_session_title_and_emits_update(tmp_path: Path) -> None:
    from fast_agent.session import SessionManager

    manager = SessionManager(home_override=tmp_path / ".fast-agent", respect_env_override=False)
    try:
        session = manager.create_session_with_id("acp-session-1")
        updates: list[str] = []
        agent = _Agent(session_manager=manager)
        handler = make_slash_handler(_App(), agent, session_id="acp-session-1")

        async def fake_send_session_info_update() -> None:
            updates.append(handler.session_id)

        handler._send_session_info_update = fake_send_session_info_update  # type: ignore[method-assign]

        available = {command.name: command for command in handler.get_available_commands()}
        assert "rename" in available
        assert available["rename"].input is not None
        assert available["rename"].input.root.hint == "<text>"

        output = await handler.execute_command("rename", "Sprint Notes")

        assert "Session title set: Sprint Notes" in output
        assert session.snapshot.metadata.title == "Sprint Notes"
        assert updates == ["acp-session-1"]

        empty_output = await handler.execute_command("rename", "")
        assert "Usage: /session title <text> (or /rename <text>)" in empty_output
        assert updates == ["acp-session-1"]
    finally:
        manager.close()


@pytest.mark.parametrize("source", ["native", "global", "agent", "no_plugin_hint"])
def test_acp_session_listing_displays_active_browser_metadata(source: str) -> None:
    app = _App()
    agent = _Agent()
    global_spec = PluginCommandActionSpec(
        "session",
        "Search archived sessions",
        "./browser.py:run",
        input_hint="[query]" if source != "no_plugin_hint" else None,
    )
    agent_spec = PluginCommandActionSpec(
        "session", "Find project sessions", "./project.py:run", input_hint="[project]"
    )
    app.plugin_commands = {"session": global_spec} if source != "native" else None
    agent.config = SimpleNamespace(commands={"session": agent_spec} if source == "agent" else None)
    handler = make_slash_handler(app, agent)

    [command] = [item for item in handler.get_available_commands() if item.name == "session"]
    assert command.input is not None
    hint = command.input.root.hint
    assert "resume" in hint and "export" in hint
    if source == "native":
        assert command.description == "List or manage sessions"
        return

    active = agent_spec if source == "agent" else global_spec
    assert active.description in command.description
    assert "/session list" in command.description
    if active.input_hint:
        assert active.input_hint in hint
    if source == "agent":
        assert global_spec.description not in command.description
        assert "[query]" not in hint


class _ACPAwareAgent(_Agent):
    acp = None
    is_acp_mode = True
    acp_session_commands_allowlist: set[str] | None = None

    def acp_mode_info(self) -> None:
        return None


@pytest.mark.asyncio
async def test_acp_session_listing_does_not_advertise_shadowed_plugin() -> None:
    agent = _ACPAwareAgent()
    browse = AsyncMock(return_value="Agent browser")
    agent.acp_commands = {"session": ACPCommand("Agent browser", browse)}
    agent.config = SimpleNamespace(
        commands={"session": PluginCommandActionSpec("session", "Browse", "./browser.py:run")}
    )
    handler = make_slash_handler(_App(), agent)

    [command] = [item for item in handler.get_available_commands() if item.name == "session"]
    assert command.description == "List or manage sessions"
    assert await handler.execute_command("session", "") == "Agent browser"
    browse.assert_awaited_once_with("")


@pytest.mark.asyncio
async def test_session_browser_respects_native_commands_and_agent_policy(monkeypatch) -> None:
    app = _App()
    spec = PluginCommandActionSpec("session", "Browse", "./browser.py:run")
    app.plugin_commands = {"session": spec}
    agent = _ACPAwareAgent()
    handler = make_slash_handler(app, agent)
    browser = AsyncMock(return_value="Search results")
    monkeypatch.setattr(handler, "_execute_plugin_command_action", browser)

    assert [c.name for c in handler.get_available_commands()].count("session") == 1
    assert "# sessions" in await handler.execute_command("session", "list")
    browser.assert_not_called()
    assert await handler.execute_command("session", "here sqlite") == "Search results"
    agent.acp_session_commands_allowlist = {"status"}
    assert "session" not in {c.name for c in handler.get_available_commands()}
    assert await handler.execute_command("session", "") == "Unknown command: /session"
    browser.assert_awaited_once()
