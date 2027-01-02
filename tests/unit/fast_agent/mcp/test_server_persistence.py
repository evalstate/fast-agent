"""F5 file actions cross the live connection, config and startup boundaries."""

from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest
import yaml
from mcp_types import LATEST_PROTOCOL_VERSION, ListToolsResult, ServerCapabilities

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.commands.context import StaticAgentProvider
from fast_agent.commands.harness import execute_harness_command
from fast_agent.config import MCPServerAuthSettings, MCPServerSettings, get_settings
from fast_agent.context import Context
from fast_agent.mcp.mcp_aggregator import MCPAttachOptions
from fast_agent.mcp.runtime import AgentMcpRuntime
from fast_agent.mcp.server_entry import McpEnvBinding, McpServerDraft, draft_from_card
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, TextEvent
from tests.support.mcp_lifecycle import seed_attachment
from tests.unit.fast_agent.ui.live.test_harness_sheet import _controller, _detail

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.server_entry import EntryKind
    from fast_agent.ui.live.harness_sheet import HarnessSheet


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "user"
    home.mkdir()
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.chdir(project)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.setattr("fast_agent.config._settings", None)
    return project


def _agent(project: Path, monkeypatch: pytest.MonkeyPatch) -> McpAgent:
    settings = get_settings(home=project / ".fast-agent")
    agent = McpAgent(
        AgentConfig("dev", skills=[]),
        connection_persistence=False,
        context=Context(config=settings, server_registry=ServerRegistry(settings)),
    )
    caps = ServerCapabilities.model_validate({"tools": {}})
    monkeypatch.setattr(agent.aggregator, "get_capabilities", AsyncMock(return_value=caps))
    monkeypatch.setattr(
        agent.aggregator, "run_on_server", AsyncMock(return_value=ListToolsResult(tools=[]))
    )
    return agent


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "auth", ["private-token", "$DOCS_SECRET", "${DOCS_SECRET}", "${DOCS_SECRET:private-fallback}"]
)
async def test_promote_live_connection_to_global_then_turn_off_auto_connect(
    project: Path, monkeypatch: pytest.MonkeyPatch, auth: str
) -> None:
    monkeypatch.setenv("DOCS_SECRET", "private-token")
    keep_reference = auth in ("$DOCS_SECRET", "${DOCS_SECRET}")
    global_file = project.parent / "user" / ".fast-agent" / "fast-agent.yaml"
    agent = _agent(project, monkeypatch)
    provider = StaticAgentProvider({"dev": agent})
    monkeypatch.setattr(provider, "mcp_runtime", AgentMcpRuntime(lambda _: agent), raising=False)
    assert agent.context is not None
    io = LiveCommandIO(settings=agent.context.config)
    config = agent.mcp_config
    try:
        await agent.aggregator.load_servers()
        await dispatch_live_slash_command(
            f"/connect --name docs --auth {auth} https://example.org/mcp",
            prompt_provider=provider,
            current_agent="dev",
            available_agents=["dev"],
            io=io,
        )
        live = agent.list_attached_mcp_server_configs()["docs"]
        assert live.headers == {"Authorization": "Bearer private-token"}
        sheet = _controller(agent).build_harness_sheet(io, lambda: False)
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("e"))
        assert "https://example.org/mcp" in sheet.frame().prompt
        assert "private-token" not in repr(sheet.frame())
        sheet.handle(TextEvent("API reference"))
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("g"))
        rows = {row.label: row.meta for row in sheet.frame().rows}
        assert "[Off]" in rows["Auto-connect"]
        assert ("${DOCS_SECRET}" in rows["HTTP header"]) is keep_reference
        assert "private-" not in repr(sheet.frame())
        sheet.handle(KeyEvent("tab"))
        sheet.handle(KeyEvent("space"))
        sheet.handle(KeyEvent("enter"))
        assert str(global_file) in sheet.frame().prompt
        assert "Auto-connect: On" in sheet.frame().prompt
        assert ("Authorization: Bearer ${DOCS_SECRET}" in sheet.frame().prompt) is keep_reference
        assert "private-" not in repr(sheet.frame())
        sheet.handle(KeyEvent("escape"))
        assert not global_file.exists()
        assert config.get("docs").source == "runtime"
        sheet.handle(KeyEvent("enter"))
        sheet.handle(KeyEvent("enter"))
        assert sheet.frame().status == "Saved to global config."
        assert global_file.exists() and not (project / ".fast-agent" / "fast-agent.yaml").exists()
        raw = global_file.read_text()
        assert "private-" not in raw
        assert ("headers" in raw) is keep_reference
        assert ("Bearer ${DOCS_SECRET}" in raw) is keep_reference
        assert agent.list_attached_mcp_server_configs()["docs"] == live
        assert config.get("docs").auto_connect
        assert config.get("docs").source == "global"

        await agent.detach_mcp_server("docs")
        assert config.get("docs").state == "detached"
        monkeypatch.setenv("DOCS_SECRET", "rotated-token")
        other = get_settings(home=project.parent / "other")
        assert other.mcp is not None
        saved = other.mcp.servers["docs"]
        assert saved._from_global_home and saved.auto_connect and saved.load_on_start
        assert saved.url == live.url and saved.description == "API reference"
        assert saved.headers == (
            {"Authorization": "Bearer rotated-token"} if keep_reference else None
        )
        assert not saved.auth and not saved.access_token

        sheet = _controller(agent).build_harness_sheet(io, lambda: False)
        sheet.focus_mcp("docs")
        sheet.handle(TextEvent("e"))
        rows = {row.label: row.meta for row in sheet.frame().rows}
        assert "[Global]" in rows["Save to"] and "[On]" in rows["Auto-connect"]
        for key in ("tab", "tab", "space", "enter", "enter"):
            sheet.handle(KeyEvent(key))
        assert not config.get("docs").auto_connect
        assert not yaml.safe_load(global_file.read_text())["mcp"]["servers"]["docs"]["auto_connect"]
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("kind", "target"), [("npx", "-y @org/server"), ("uvx", "mcp-server-fetch")]
)
async def test_promote_session_launcher_to_project_survives_disconnect(
    project: Path, monkeypatch: pytest.MonkeyPatch, kind: EntryKind, target: str
) -> None:
    file = project / "fastagent.config.yaml"
    file.write_text('# keep this comment\ndefault_model: "passthrough"\n')
    agent = _agent(project, monkeypatch)
    config = agent.mcp_config
    try:
        monkeypatch.setenv("DOCS_SECRET", "private-value")
        reference = "API_KEY=$DOCS_SECRET" if kind == "npx" else "${DOCS_SECRET}"
        child_key = "API_KEY" if kind == "npx" else "DOCS_SECRET"
        draft = McpServerDraft("docs", kind, target, binding=McpEnvBinding.parse(kind, reference))
        config.save(draft)
        await agent.attach_mcp_server(server_name="docs")
        assert agent.list_attached_mcp_server_configs()["docs"].env == {child_key: "private-value"}
        attached = config.get("docs")
        saved = config.persist(
            config.draft(attached),
            replacing=attached,
            scope="project",
            path=file,
            auto_connect=False,
        )
        assert saved.state == "attached" and not saved.auto_connect
        assert not config.session_keys()
        assert agent.context is not None
        registry = agent.context.server_registry
        assert registry is not None and registry.get_attachment_owners("docs")
        await agent.detach_mcp_server("docs")
        assert not registry.get_attachment_owners("docs")
        assert config.get("docs").state == "detached"
        assert '# keep this comment\ndefault_model: "passthrough"' in file.read_text()
        assert "private-value" not in file.read_text()
        assert yaml.safe_load(file.read_text())["mcp"]["servers"]["docs"]["env"] == {
            child_key: "${DOCS_SECRET}"
        }
        monkeypatch.setenv("DOCS_SECRET", "rotated-value")
        loaded = get_settings(config_path=file)
        assert loaded.mcp is not None
        shortcut = loaded.mcp.servers["docs"]
        assert shortcut.env == {child_key: "rotated-value"}
        assert shortcut.command == kind and shortcut.args == target.split()
        assert not shortcut.auto_connect and not shortcut.load_on_start
    finally:
        await agent.shutdown()


def _http_header_form(agent: McpAgent) -> HarnessSheet:
    sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
    sheet.handle(KeyEvent("tab"))
    sheet.handle(TextEvent("a"))
    sheet.handle(TextEvent("docs"))
    sheet.handle(KeyEvent("tab"))
    sheet.handle(KeyEvent("tab"))
    sheet.handle(PasteEvent("https://example.org/mcp"))
    for _ in range(3):
        sheet.handle(KeyEvent("tab"))
    return sheet


@pytest.mark.asyncio
async def test_f5_header_is_private_editable_and_saved_as_a_reference(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DOCS_SECRET", "private-value")
    file = project / ".fast-agent" / "fast-agent.yaml"
    agent = _agent(project, monkeypatch)
    try:
        sheet = _http_header_form(agent)
        frame = sheet.frame()
        assert frame.rows[frame.cursor].label == "HTTP header"
        assert "Authorization: Bearer ${TOKEN}" in frame.rows[frame.cursor].meta
        assert "X-API-Key" in frame.status
        sheet.handle(PasteEvent("${DOCS_SECRET}"))
        sheet.handle(KeyEvent("enter"))
        assert not file.exists()
        report = await execute_harness_command(agent, "/mcp config docs")
        assert "private-value" not in report and "DOCS_SECRET" not in report
        await agent.attach_mcp_server(server_name="docs")
        assert agent.list_attached_mcp_server_configs()["docs"].headers == {
            "Authorization": "Bearer private-value"
        }
        await agent.detach_mcp_server("docs")

        # A target edit must drop the reference rather than send it to a different host.
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("e"))
        assert "Authorization: Bearer ${DOCS_SECRET}" in repr(sheet.frame())
        assert "private-value" not in repr(sheet.frame())
        sheet.handle(KeyEvent("shift_tab"))
        sheet.handle(KeyEvent("ctrl_u"))
        sheet.handle(PasteEvent("https://other.example/mcp"))
        assert "DOCS_SECRET" not in repr(sheet.frame())
        sheet.handle(KeyEvent("escape"))

        # A binding-only edit should update the detached session, not just its description.
        sheet.handle(TextEvent("e"))
        sheet.handle(KeyEvent("tab"))
        sheet.handle(KeyEvent("tab"))
        sheet.handle(KeyEvent("ctrl_u"))
        sheet.handle(KeyEvent("enter"))
        config = agent.mcp_config
        assert config.draft(config.get("docs")).binding is None

        sheet.handle(TextEvent("e"))
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("p"))
        sheet.handle(KeyEvent("tab"))
        sheet.handle(KeyEvent("tab"))
        sheet.handle(KeyEvent("ctrl_u"))
        sheet.handle(PasteEvent("X-API-Key: $DOCS_SECRET"))
        sheet.handle(KeyEvent("enter"))
        assert "X-API-Key: ${DOCS_SECRET}" in sheet.frame().prompt
        assert "private-value" not in repr(sheet.frame()) and not file.exists()
        sheet.handle(KeyEvent("enter"))
        raw = file.read_text()
        assert "private-value" not in raw
        assert yaml.safe_load(raw)["mcp"]["servers"]["docs"]["headers"] == {
            "X-API-Key": "${DOCS_SECRET}"
        }
        await agent.attach_mcp_server(server_name="docs")
        assert agent.list_attached_mcp_server_configs()["docs"].headers == {
            "X-API-Key": "private-value"
        }
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_f5_rejects_literal_missing_and_invalid_header_values_without_writing(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DOCS_SECRET", raising=False)
    agent = _agent(project, monkeypatch)
    try:
        sheet = _http_header_form(agent)
        sheet.handle(PasteEvent("Authorization: Bearer private-value"))
        assert "literal" in sheet.frame().status
        assert "private-value" not in repr(sheet.frame())
        sheet.handle(PasteEvent("Authorization: Bearer ${DOCS_SECRET}"))
        sheet.handle(KeyEvent("enter"))
        assert "Set DOCS_SECRET" in sheet.frame().status
        monkeypatch.setenv("DOCS_SECRET", "private-value\r\nX-Bad: 1")
        sheet.handle(KeyEvent("shift_tab"))
        sheet.handle(TextEvent("p"))
        sheet.handle(KeyEvent("enter"))
        sheet.handle(KeyEvent("enter"))
        assert "valid HTTP" in sheet.frame().status and "private-value" not in repr(sheet.frame())
        assert not (project / ".fast-agent" / "fast-agent.yaml").exists()
        assert not agent.mcp_config.servers()
    finally:
        await agent.shutdown()


@pytest.mark.parametrize(
    ("kind", "binding"),
    [
        ("http", "Authorization: Bearer private-value"),
        ("http", "${TOKEN:private-value}"),
        ("http", "Bad Name: ${TOKEN}"),
        ("http", "Host: ${TOKEN}"),
        ("http", "Content-Length: ${TOKEN}"),
        ("uvx", "NAME=private-value"),
        ("npx", "BAD NAME=${TOKEN}"),
    ],
)
def test_invalid_binding_never_echoes_input(kind: EntryKind, binding: str) -> None:
    with pytest.raises(ValueError) as exc:
        McpEnvBinding.parse(kind, binding)
    assert "private-value" not in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["Global", "Project"])
async def test_edit_saved_entry_defaults_to_its_file_and_allows_session_override(
    project: Path, monkeypatch: pytest.MonkeyPatch, origin: str
) -> None:
    directory = project.parent / "user" if origin == "Global" else project
    path = directory / ".fast-agent" / "fast-agent.yaml"
    path.parent.mkdir()
    monkeypatch.setenv("AUTH_TEST", "private-value")
    original = (
        'mcp:\n  servers:\n    docs:\n      url: "https://example.org/mcp"\n'
        '      headers: {X-Api: "${AUTH_TEST}"}\n      description: "Reference"\n'
    )
    if origin == "Project":
        original += "      auto_connect: true\n      load_on_start: false\n"
    path.write_text(original)
    agent = _agent(project, monkeypatch)
    try:
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.focus_mcp("docs")
        sheet.handle(TextEvent("e"))
        frame = sheet.frame()
        assert origin in frame.summary and "https://example.org/mcp" in frame.prompt
        rows = {row.label: row.meta for row in frame.rows}
        assert f"[{origin}]" in rows["Save to"] and "[Keep]" in rows["Connection"]
        assert "HTTP header" not in rows and "Endpoint" not in rows
        assert "private-value" not in repr(frame)
        sheet.handle(KeyEvent("enter"))
        assert "No changes" in sheet.frame().status
        sheet.handle(TextEvent(" manual"))
        sheet.handle(KeyEvent("enter"))
        assert str(path) in sheet.frame().prompt and "Reference manual" in sheet.frame().prompt
        assert "Target: unchanged" in sheet.frame().prompt
        assert path.read_text() == original

        # Back out of file review and apply the same edit for this session only.
        sheet.handle(KeyEvent("escape"))
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("s"))
        assert not any(row.key == "auto_connect" for row in sheet.frame().rows)
        sheet.handle(KeyEvent("enter"))
        assert agent.mcp_config.get("docs").description_overridden
        assert path.read_text() == original

        # Reopening a temporary override must not silently promote it.
        sheet.handle(TextEvent("e"))
        assert "Session override" in sheet.frame().status
        sheet.handle(KeyEvent("tab"))
        sheet.handle(KeyEvent("right"))
        sheet.handle(KeyEvent("enter"))
        assert path.read_text() == original
        sheet.handle(KeyEvent("enter"))
        assert not agent.mcp_config.get("docs").description_overridden
        expected = yaml.safe_load(original)
        expected["mcp"]["servers"]["docs"]["description"] = "Reference manual"
        assert yaml.safe_load(path.read_text()) == expected
        assert not agent.aggregator.initialized
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("temporary", [False, True])
async def test_keep_does_not_save_an_abandoned_replacement(
    project: Path, monkeypatch: pytest.MonkeyPatch, temporary: bool
) -> None:
    path = project / "fast-agent.yaml"
    path.write_text("mcp:\n  servers:\n    docs:\n      target: uvx docs-server\n")
    agent = _agent(project, monkeypatch)
    try:
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.focus_mcp("docs")
        sheet.handle(TextEvent("e"))
        assert "uvx" in sheet.frame().prompt and "docs-server" not in repr(sheet.frame())
        sheet.handle(TextEvent("Reference"))
        sheet.handle(KeyEvent("shift_tab"))  # Connection
        sheet.handle(KeyEvent("space"))
        sheet.handle(KeyEvent("enter"))
        assert "replacement target" in sheet.frame().status
        sheet.handle(KeyEvent("tab"))  # Type
        sheet.handle(TextEvent("h"))
        sheet.handle(KeyEvent("tab"))  # Endpoint
        sheet.handle(PasteEvent("https://other.example.org/mcp"))
        sheet.handle(KeyEvent("shift_tab"))
        sheet.handle(KeyEvent("shift_tab"))
        sheet.handle(KeyEvent("space"))  # Keep
        if temporary:
            sheet.handle(KeyEvent("shift_tab"))  # Auto-connect
            sheet.handle(KeyEvent("shift_tab"))  # Save to
            sheet.handle(TextEvent("s"))
        else:
            sheet.handle(KeyEvent("enter"))
            assert "other.example.org" not in repr(sheet.frame())
        sheet.handle(KeyEvent("enter"))
        saved = agent.mcp_config.get("docs")
        assert saved.launcher == "uvx" and saved.description == "Reference"
        assert saved.description_overridden is temporary
        expected = {"target": "uvx docs-server"}
        if not temporary:
            expected["description"] = "Reference"
        assert yaml.safe_load(path.read_text())["mcp"]["servers"]["docs"] == expected
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_auto_connect_edit_keeps_raw_settings_and_rejects_changed_target(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = project / "fast-agent.yaml"
    file.write_text(
        'mcp:\n  servers:\n    docs:\n      target: "https://example.org/mcp"  # keep\n'
        '      headers: {X-Api: "${AUTH_TEST}"}\n'
    )
    monkeypatch.setenv("AUTH_TEST", "private-value")
    agent = _agent(project, monkeypatch)
    config = agent.mcp_config
    try:
        current = config.get("docs")
        edit = replace(config.draft(current), description="New docs")
        assert not edit.target
        saved = config.persist(
            edit, replacing=current, scope="project", path=file, auto_connect=True
        )
        assert saved.auto_connect and saved.state == "detached"
        contents = file.read_text()
        assert (
            "private-value" not in contents and "${AUTH_TEST}" in contents and "# keep" in contents
        )
        with pytest.raises(ValueError, match="extra settings"):
            config.persist(
                replace(edit, target="https://other.example/mcp"),
                replacing=saved,
                scope="project",
                path=file,
                auto_connect=True,
            )
        assert file.read_text() == contents
        external = contents.replace("example.org", "changed.example")
        file.write_text(external)
        with pytest.raises(ValueError, match="changed"):
            config.persist(edit, replacing=saved, scope="project", path=file, auto_connect=False)
        assert file.read_text() == external and config.get("docs") == saved
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_new_card_keeps_network_policy_and_write_failure_keeps_inventory(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = project / ".fast-agent" / "fast-agent.yaml"
    agent = _agent(project, monkeypatch)
    config = agent.mcp_config
    try:
        draft = draft_from_card(
            '{"name":"org/docs","title":"Docs","remotes":[{"type":"streamable-http","url":"https://example.org/exact"}]}'
        )
        with monkeypatch.context() as patch:
            patch.setattr(
                "fast_agent.session.atomic_io.os.replace",
                Mock(side_effect=PermissionError("test")),
            )
            with pytest.raises(ValueError, match="write"):
                config.persist(draft, scope="project", path=file, auto_connect=True)
        assert not file.exists() and not config.servers()
        config.persist(draft, scope="project", path=file, auto_connect=True)
        assert not agent.aggregator.initialized
        loaded = get_settings(config_path=file)
        assert loaded.mcp is not None
        docs = loaded.mcp.servers["docs"]
        assert docs.url == "https://example.org/exact" and docs.disallow_private_networks
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_space_proxy_header_does_not_imply_a_login_and_keyring_check_is_explicit(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = get_settings(home=project / ".fast-agent")
    registry = ServerRegistry(settings)
    registry.register_central(
        "gist",
        MCPServerSettings(
            url="https://demo-gist.hf.space/mcp",
            headers={"X-HF-Authorization": "Bearer private-proxy-token"},
        ),
    )
    registry.register_central(
        "memory",
        MCPServerSettings(
            url="https://other.example/mcp", auth=MCPServerAuthSettings(persist="memory")
        ),
    )
    agent = McpAgent(
        AgentConfig("dev", skills=[]), context=Context(config=settings, server_registry=registry)
    )
    lookup = Mock(side_effect=["private-token", None, RuntimeError("private-keyring-error")])
    monkeypatch.setattr("keyring.get_password", lookup)
    try:
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.focus_mcp("gist")
        assert "OAuth: Enabled by default" in _detail(sheet)
        assert "Saved login: Not checked" in _detail(sheet)
        assert "HTTP headers: configured" in _detail(sheet)
        assert any(h.key == "v" for h in sheet.frame().hints)
        lookup.assert_not_called()

        for expected in ("Found in keyring", "None found in keyring", "Keyring unavailable"):
            step = sheet.handle(TextEvent("v"))
            assert step.effect
            await step.effect()
            assert f"Saved login: {expected}" in _detail(sheet)
            assert "Signed in" not in _detail(sheet)
            assert "private-" not in repr(sheet.frame())
        assert lookup.call_count == 3
        lookup.assert_called_with("fast-agent-mcp", "oauth:tokens:https://demo-gist.hf.space")

        sheet.focus_mcp("memory")
        assert "OAuth: Configured" in _detail(sheet)
        assert "Login storage: Session only" in _detail(sheet)
        assert not any(h.key == "v" for h in sheet.frame().hints)
        assert sheet.handle(TextEvent("v")).effect is None
        assert lookup.call_count == 3
        assert not agent.aggregator.initialized
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("auth", ["oauth", "header", "skip-oauth"])
async def test_auth_display_tracks_the_connection_not_the_server_name(
    project: Path, monkeypatch: pytest.MonkeyPatch, auth: str
) -> None:
    oauth = auth == "oauth"
    skip = auth == "skip-oauth"
    settings = get_settings(home=project / ".fast-agent")
    registry = ServerRegistry(settings)
    config = MCPServerSettings(
        url="https://example.org:8443/api/mcp?private=value",
        auth=MCPServerAuthSettings(oauth=True) if oauth or skip else None,
        headers={"Authorization": "Bearer private-token"} if auth == "header" else None,
    )
    registry.register_central("docs", config)

    def sign(request: httpx2.Request) -> httpx2.Request:
        request.headers["Authorization"] = "Bearer private-token"
        return request

    def server(request: httpx2.Request) -> httpx2.Response:
        assert request.headers.get("Authorization") == (None if skip else "Bearer private-token")
        payload = json.loads(request.content)
        result: dict[str, object] = {"resultType": "complete"}
        if payload["method"] == "server/discover":
            result.update(supportedVersions=[LATEST_PROTOCOL_VERSION], capabilities={"tools": {}})
        else:
            result.update(tools=[], ttlMs=0, cacheScope="private")
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": payload["id"], "result": result})

    monkeypatch.setattr(
        "fast_agent.mcp.client_gateway.build_oauth_provider", Mock(return_value=sign)
    )
    monkeypatch.setattr(
        "fast_agent.mcp.client_gateway.httpx2.AsyncClient",
        partial(httpx2.AsyncClient, transport=httpx2.MockTransport(server)),
    )
    agent = McpAgent(
        AgentConfig("dev", skills=[]),
        connection_persistence=True,
        context=Context(config=settings, server_registry=registry),
    )

    def inspect() -> str:
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.focus_mcp("docs")
        assert "private" not in repr(sheet.frame())
        return _detail(sheet)

    try:
        await agent.initialize()
        assert "URL: https://example.org:8443/api/mcp" in inspect()
        assert ("OAuth: Configured" in inspect()) is (oauth or skip)
        assert ("Saved login: Not checked" in inspect()) is (oauth or skip)
        assert ("OAuth off" in inspect()) is (auth == "header")
        if skip:
            await agent.attach_mcp_server(
                server_name="docs", options=MCPAttachOptions(trigger_oauth=False)
            )
        else:
            controller = _controller(agent)
            controller.prompt_provider.mcp_runtime = AgentMcpRuntime(lambda _: agent)
            sheet = controller.build_harness_sheet(LiveCommandIO(settings=settings), lambda: False)
            sheet.focus_mcp("docs")
            step = sheet.handle(TextEvent("c"))
            assert step.effect
            await step.effect()
            assert "connected" in sheet.frame().status
            assert ("OAuth: Signed in" in _detail(sheet)) is oauth
            assert "private" not in repr(sheet.frame())
        status = (await agent.get_local_server_status())["docs"]
        assert status.oauth_succeeded is oauth
        if skip:
            assert status.auth_mode == "none"
            assert "OAuth: Disabled" in inspect() and "Saved login:" not in inspect()
        assert status.endpoint == "https://example.org:8443/api/mcp"
        assert ("OAuth: Signed in" in inspect()) is oauth
        await agent.detach_mcp_server("docs")
        assert "OAuth: Signed in" not in inspect()
        if skip:
            assert "OAuth: Configured" in inspect()  # --no-oauth did not change the file policy.
        assert ("signed in earlier this session" in inspect()) is oauth
        agent.mcp_config.save(
            McpServerDraft("docs", target="https://other.org/mcp"),
            replacing=agent.mcp_config.get("docs"),
        )
        assert "https://other.org/mcp" in inspect()
        assert "signed in earlier" not in inspect()
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [
        MCPServerSettings(url="https://example.org/mcp?token=private-token"),
        MCPServerSettings(url="https://example.org/token/private-token"),
        MCPServerSettings(command="uvx", args=["fetch", "--key", "private-token"]),
        MCPServerSettings(command="private-token"),
    ],
)
async def test_unsafe_runtime_targets_cannot_be_copied(
    project: Path, monkeypatch: pytest.MonkeyPatch, server: MCPServerSettings
) -> None:
    agent = _agent(project, monkeypatch)
    assert agent.context is not None
    registry = agent.context.server_registry
    assert registry is not None
    registry.register_runtime("docs", server)
    seed_attachment(agent.aggregator, "docs")
    config = agent.mcp_config
    try:
        attached = config.get("docs")
        assert not config.draft(attached).target and not config.destinations(attached)
        sheet = _controller(agent).build_harness_sheet(LiveCommandIO(), lambda: False)
        sheet.handle(KeyEvent("tab"))
        sheet.handle(TextEvent("e"))
        assert "private-token" not in repr(sheet.frame())
    finally:
        await agent.shutdown()
