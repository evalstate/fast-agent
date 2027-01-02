"""Unit tests for /discover command payloads, parser, completer, routing, plugin offer, and CLI."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from fast_agent.cli import __main__ as cli_main
from fast_agent.cli.commands import discover as discover_cli
from fast_agent.cli.plugin_offer import offer_recommended_plugins
from fast_agent.commands.command_catalog import get_command_action_spec, get_command_spec
from fast_agent.commands.context import (
    CommandContext,
    NonInteractiveCommandIOBase,
    StaticAgentProvider,
)
from fast_agent.commands.mcp_command_intents import (
    MCP_TOP_LEVEL_ACTION_DESCRIPTIONS,
    MCP_TOP_LEVEL_ACTIONS,
)
from fast_agent.commands.payload_routes import (
    OUTCOME_ROUTES_BY_PAYLOAD_TYPE,
    dispatch_standard_command_payload,
)
from fast_agent.commands.results import CommandOutcome
from fast_agent.config.discovery import DiscoverySettings
from fast_agent.config.settings import Settings
from fast_agent.discovery.models import (
    ArtifactRef,
    DiscoverCommandOptions,
    DiscoveredResource,
    DiscoveryDiagnostic,
    DiscoverySnapshot,
    DiscoverySourceRef,
    ProbeRecord,
)
from fast_agent.ui.command_payloads import DiscoverCommand, is_command_payload
from fast_agent.ui.prompt.completer import CompletionEngine
from fast_agent.ui.prompt.parser import parse_special_input

if TYPE_CHECKING:
    from pathlib import Path


class _NullIO(NonInteractiveCommandIOBase):
    async def emit(self, message: Any) -> None:
        del message


def _complete(completer: CompletionEngine, text: str) -> list[tuple[str, str]]:
    doc = text
    return [
        (c.text, c.display_meta_text if hasattr(c, "display_meta_text") else str(c.display_meta))
        for c in completer.complete(doc, completion_requested=True)
    ]


# --- 1. Parser & Catalog tests ---


def test_parse_discover_and_aliases() -> None:
    bare = parse_special_input("/discover")
    assert bare == DiscoverCommand(argument=None, preset_kind=None)
    assert is_command_payload(bare)

    site_and_query = parse_special_input("/discover huggingface.co flux --kind mcp")
    assert site_and_query == DiscoverCommand(
        argument="huggingface.co flux --kind mcp",
        preset_kind=None,
    )

    mcp_bare = parse_special_input("/mcp discover")
    assert mcp_bare == DiscoverCommand(argument=None, preset_kind="mcp")

    mcp_args = parse_special_input("/mcp discover huggingface.co weather")
    assert mcp_args == DiscoverCommand(argument="huggingface.co weather", preset_kind="mcp")

    skills_bare = parse_special_input("/skills discover")
    assert skills_bare == DiscoverCommand(argument=None, preset_kind="skill")

    skills_args = parse_special_input("/skills discover huggingface.co pdf")
    assert skills_args == DiscoverCommand(argument="huggingface.co pdf", preset_kind="skill")


def test_command_catalog_and_mcp_intents_include_discover() -> None:
    discover_spec = get_command_spec("discover")
    assert discover_spec is not None
    assert get_command_action_spec("discover", "search") is not None
    assert get_command_action_spec("discover", "site") is not None
    assert get_command_action_spec("discover", "tools") is not None
    assert get_command_action_spec("discover", "allow") is not None
    assert get_command_action_spec("discover", "help") is not None

    skills_discover = get_command_action_spec("skills", "discover")
    assert skills_discover is not None
    assert skills_discover.action == "discover"

    assert "discover" in MCP_TOP_LEVEL_ACTIONS
    assert "discover" in MCP_TOP_LEVEL_ACTION_DESCRIPTIONS


# --- 2. Completer tests ---


def test_completer_discover_first_token_and_subcommands(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        discovery=DiscoverySettings(
            allow_private_origins=["https://registry.internal:8443", "https://hub.corp.local"],
        )
    )
    monkeypatch.setattr("fast_agent.ui.prompt.completer.get_settings", lambda: settings)

    completer = CompletionEngine(agents=["default"])

    top_level = _complete(completer, "/dis")
    assert any(text == "discover" for text, _ in top_level)

    first_tokens = dict(_complete(completer, "/discover "))
    assert "huggingface.co" in first_tokens
    assert first_tokens["huggingface.co"] == "inspect site storefront"
    assert first_tokens["tools"] == "manage discover model tools"
    assert first_tokens["allow"] == "manage private-origin allowlist"
    assert "--kind" in first_tokens
    assert "--federation" in first_tokens
    assert "--json" in first_tokens

    tools_tokens = [text for text, _ in _complete(completer, "/discover tools ")]
    assert tools_tokens == ["status", "on", "off"]

    allow_tokens = [text for text, _ in _complete(completer, "/discover allow ")]
    assert allow_tokens == ["list", "add", "remove"]

    remove_tokens = [text for text, _ in _complete(completer, "/discover allow remove ")]
    assert remove_tokens == ["https://hub.corp.local", "https://registry.internal:8443"]

    kind_tokens = [text for text, _ in _complete(completer, "/discover --kind ")]
    assert kind_tokens == ["mcp", "skill", "doc", "a2a", "plugin", "catalog", "registry"]

    kind_eq_tokens = [text for text, _ in _complete(completer, "/discover --kind=m")]
    assert kind_eq_tokens == ["--kind=mcp"]

    fed_tokens = [text for text, _ in _complete(completer, "/discover --federation ")]
    assert fed_tokens == ["auto", "referrals", "none"]

    mcp_discover_tokens = dict(_complete(completer, "/mcp discover "))
    assert "huggingface.co" in mcp_discover_tokens
    assert "tools" not in mcp_discover_tokens
    assert "allow" not in mcp_discover_tokens

    skills_discover_tokens = dict(_complete(completer, "/skills discover "))
    assert "huggingface.co" in skills_discover_tokens
    assert "tools" not in skills_discover_tokens
    assert "allow" not in skills_discover_tokens


# --- 3. Payload route tests ---


@pytest.mark.asyncio
async def test_payload_routes_dispatches_discover(monkeypatch: pytest.MonkeyPatch) -> None:
    assert DiscoverCommand in OUTCOME_ROUTES_BY_PAYLOAD_TYPE

    captured: dict[str, Any] = {}

    async def _fake_handler(
        ctx: CommandContext,
        *,
        agent_name: str,
        argument: str | None = None,
        preset_kind: str | None = None,
        manager: Any = None,
        **_kwargs: Any,
    ) -> CommandOutcome:
        captured.update(
            agent_name=agent_name,
            argument=argument,
            preset_kind=preset_kind,
            manager=manager,
        )
        out = CommandOutcome()
        out.add_message("ok")
        return out

    from fast_agent.commands import payload_routes

    orig_route = payload_routes.OUTCOME_ROUTES_BY_PAYLOAD_TYPE[DiscoverCommand]
    monkeypatch.setitem(
        payload_routes.OUTCOME_ROUTES_BY_PAYLOAD_TYPE,
        DiscoverCommand,
        payload_routes.CommandOutcomeRoute(DiscoverCommand, "catalog", "discover", _fake_handler),
    )
    try:
        ctx = CommandContext(
            agent_provider=StaticAgentProvider({}),
            current_agent_name="main",
            io=_NullIO(),
        )
        outcome = await dispatch_standard_command_payload(
            DiscoverCommand(argument="huggingface.co", preset_kind="mcp"),
            context=ctx,
            prompt_provider=SimpleNamespace(mcp_runtime="runtime-sentinel"),
            current_agent="main",
        )
        assert outcome is not None
        assert captured == {
            "agent_name": "main",
            "argument": "huggingface.co",
            "preset_kind": "mcp",
            "manager": "runtime-sentinel",
        }

        err_outcome = await dispatch_standard_command_payload(
            DiscoverCommand(error="bad discover input"),
            context=ctx,
            prompt_provider=SimpleNamespace(mcp_runtime="runtime-sentinel"),
            current_agent="main",
        )
        assert err_outcome is not None
        assert err_outcome.messages[0].channel == "error"
        assert "bad discover input" in err_outcome.messages[0].plain_text()
    finally:
        payload_routes.OUTCOME_ROUTES_BY_PAYLOAD_TYPE[DiscoverCommand] = orig_route


# --- 4. Plugin offer tests ---


def test_plugin_offer_skips_superseded_discover_plugin(tmp_path: Path) -> None:
    marketplace_payload = {
        "plugin_bundles": [{"name": "recommended", "plugins": ["discover", "other-tool"]}],
        "plugins": [
            {
                "name": "discover",
                "description": "Legacy discover plugin",
                "repo_url": "https://github.com/example/plugins",
                "path": "plugins/discover",
            },
            {
                "name": "other-tool",
                "description": "Useful recommended plugin",
                "repo_url": "https://github.com/example/plugins",
                "path": "plugins/other-tool",
            },
        ],
    }
    prompts: list[str] = []
    echoes: list[str] = []

    offer_recommended_plugins(
        global_home=tmp_path / "home",
        plugin_roots=[tmp_path / "plugins"],
        marketplace_url="https://example.com/marketplace.json",
        fetch_payload=lambda _url: marketplace_payload,
        confirm=lambda prompt: prompts.append(prompt) or False,
        echo=echoes.append,
        now=1000.0,
    )

    assert len(prompts) == 1
    assert "other-tool" in prompts[0]
    assert "discover" not in prompts[0]


def test_plugin_offer_skips_prompt_when_only_discover_is_in_bundle(tmp_path: Path) -> None:
    marketplace_payload = {
        "plugin_bundles": [{"name": "recommended", "plugins": ["discover"]}],
        "plugins": [
            {
                "name": "discover",
                "description": "Legacy discover plugin",
                "repo_url": "https://github.com/example/plugins",
                "path": "plugins/discover",
            }
        ],
    }
    prompts: list[str] = []

    offer_recommended_plugins(
        global_home=tmp_path / "home",
        plugin_roots=[tmp_path / "plugins"],
        marketplace_url="https://example.com/marketplace.json",
        fetch_payload=lambda _url: marketplace_payload,
        confirm=lambda prompt: prompts.append(prompt) or True,
        echo=lambda _msg: None,
        now=1000.0,
    )

    assert prompts == []


# --- 5. Native CLI tests ---


@pytest.mark.parametrize(
    "value", ["--serve", "--live=off", "-xx", "--image-gen=a", "--local", "--model"]
)
def test_console_preserves_discover_query_values(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    queries = []

    async def execute(options: DiscoverCommandOptions, **kwargs: Any) -> DiscoverySnapshot:
        queries.append(options.query)
        return DiscoverySnapshot(mode="search", target="https://registry.example", query=value)

    monkeypatch.setattr(discover_cli, "execute_discover_options", execute)
    monkeypatch.setattr(sys, "argv", ["fast-agent", "discover", "--query", value, "--json"])
    with pytest.raises(SystemExit) as exit_info:
        cli_main.main()

    assert exit_info.value.code == 0
    assert queries == [value]


def test_cli_discover_json_mode_and_options_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    sample_snapshot = DiscoverySnapshot(
        mode="site",
        target="https://huggingface.co",
        query="flux",
        resources=(
            DiscoveredResource(
                resource_id="res-1",
                name="HF MCP",
                kind="mcp",
                description="Hugging Face MCP server",
                artifact=ArtifactRef(
                    url="https://huggingface.co/mcp",
                    inline_data=None,
                    media_type="application/mcp-server-card+json",
                    raw_media_type="application/mcp-server-card+json",
                ),
                sources=(
                    DiscoverySourceRef(
                        kind="mcp_card",
                        method="well_known",
                        document_url="https://huggingface.co/.well-known/mcp/server-card.json",
                        title="MCP Server Card",
                    ),
                ),
                fetch_origin="https://huggingface.co",
            ),
        ),
    )

    async def _fake_execute(
        options: DiscoverCommandOptions,
        *,
        effective_settings: Any,
        authority: str = "configured_only",
    ) -> DiscoverySnapshot:
        captured["options"] = options
        captured["authority"] = authority
        captured["effective_settings"] = effective_settings
        return sample_snapshot

    monkeypatch.setattr(discover_cli, "execute_discover_options", _fake_execute)
    monkeypatch.setattr(
        discover_cli,
        "snapshot_to_json_dict",
        lambda snap: {"mode": snap.mode, "target": snap.target, "count": len(snap.resources)},
    )

    runner = CliRunner()
    result = runner.invoke(
        discover_cli.app,
        [
            "huggingface.co",
            "flux",
            "--kind",
            "mcp",
            "--federation",
            "referrals",
            "--follow-referrals",
            "--filter",
            "license=apache-2.0",
            "--context",
            "ex=https://example.com/ns#",
            "--page",
            "2",
            "--limit",
            "15",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    # Ensure pure JSON with zero Rich ANSI escape sequences
    assert "\x1b[" not in result.stdout
    parsed = json.loads(result.stdout)
    assert parsed == {"mode": "site", "target": "https://huggingface.co", "count": 1}

    opts: DiscoverCommandOptions = captured["options"]
    assert captured["authority"] == "configured_only"
    assert opts.url == "https://huggingface.co"
    assert opts.query == "flux"
    assert opts.kinds == ("mcp",)
    assert opts.federation == "referrals"
    assert opts.follow_referrals is True
    assert opts.filters == (("license", "apache-2.0"),)
    assert opts.contexts == (("ex", "https://example.com/ns#"),)
    assert opts.page == 2
    assert opts.limit == 15
    assert opts.output_json is True


def test_cli_discover_markdown_mode_and_empty_results_exit_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty_snapshot = DiscoverySnapshot(
        mode="search", target="https://registry.example/search", query="nothing"
    )

    async def _fake_execute(
        options: DiscoverCommandOptions,
        *,
        effective_settings: Any,
        authority: str = "configured_only",
    ) -> DiscoverySnapshot:
        del options, effective_settings, authority
        return empty_snapshot

    monkeypatch.setattr(discover_cli, "execute_discover_options", _fake_execute)
    monkeypatch.setattr(
        discover_cli,
        "_render_snapshot_markdown",
        lambda snap: f"# Discovery: {snap.query}\n\nNo matches found.",
    )

    runner = CliRunner()
    result = runner.invoke(discover_cli.app, ["nothing"])
    assert result.exit_code == 0
    assert "No matches found." in result.output


def test_cli_discover_error_exit_codes(monkeypatch: pytest.MonkeyPatch) -> None:
    runner = CliRunner()

    # Empty arguments -> exit 1
    res_empty = runner.invoke(discover_cli.app, [])
    assert res_empty.exit_code == 1

    # Invalid --kind -> exit 1
    res_kind = runner.invoke(discover_cli.app, ["weather", "--kind", "bogus"])
    assert res_kind.exit_code == 1

    # Invalid --filter -> exit 1
    res_filter = runner.invoke(discover_cli.app, ["weather", "--filter", "missing_equals"])
    assert res_filter.exit_code == 1

    # Blocked target snapshot (no items + error diagnostic) -> exit 1
    blocked_snapshot = DiscoverySnapshot(
        mode="site",
        target="https://10.0.0.1",
        probes=(ProbeRecord(url="https://10.0.0.1", label="origin", status="blocked"),),
        diagnostics=(
            DiscoveryDiagnostic(
                level="error",
                code="private_origin_blocked",
                message="Private origin blocked",
                url="https://10.0.0.1",
            ),
        ),
    )

    async def _fake_blocked(
        options: DiscoverCommandOptions,
        *,
        effective_settings: Any,
        authority: str = "configured_only",
    ) -> DiscoverySnapshot:
        del options, effective_settings, authority
        return blocked_snapshot

    monkeypatch.setattr(discover_cli, "execute_discover_options", _fake_blocked)
    monkeypatch.setattr(discover_cli, "snapshot_to_json_dict", lambda snap: {"target": snap.target})

    res_blocked = runner.invoke(discover_cli.app, ["https://10.0.0.1", "--json"])
    assert res_blocked.exit_code == 1
    assert json.loads(res_blocked.stdout) == {"target": "https://10.0.0.1"}

    # Exception from execute_discover_options -> exit 1
    async def _fake_boom(*_args: Any, **_kwargs: Any) -> DiscoverySnapshot:
        raise RuntimeError("network blocked")

    monkeypatch.setattr(discover_cli, "execute_discover_options", _fake_boom)
    res_boom = runner.invoke(discover_cli.app, ["huggingface.co"])
    assert res_boom.exit_code == 1
