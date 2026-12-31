from __future__ import annotations

import importlib.util
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
import yaml

from fast_agent.config import Settings

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Iterator
    from types import ModuleType

pytestmark = pytest.mark.unit

EXAMPLE_DIR = Path(__file__).parents[3] / "examples" / "mcp" / "battle-training"
AGENT_PATH = EXAMPLE_DIR / "agent.py"
CONFIG_PATH = EXAMPLE_DIR / "fast-agent.yaml"
MODULE_NAME = "battle_training_mcp_example_under_test"


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("Offline unit tests must not perform real DNS or socket I/O.")

    monkeypatch.setattr(socket, "getaddrinfo", _deny)
    monkeypatch.setattr(socket, "create_connection", _deny)


@pytest.fixture
def example_mod() -> Iterator[ModuleType]:
    spec = importlib.util.spec_from_file_location(MODULE_NAME, AGENT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(MODULE_NAME, None)


def test_fast_agent_yaml_validates_with_ssrf_guard() -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    settings = Settings.model_validate(raw)
    assert settings.mcp is not None
    server = settings.mcp.servers["battle_training"]
    assert server.transport == "http"
    assert server.url == "https://api.battle.training/mcp"
    assert server.disallow_private_networks is True
    assert server.http_timeout_seconds == 30
    assert server.http_read_timeout_seconds == 60


def test_fast_agent_decorator_uses_read_only_allowlist(example_mod: ModuleType) -> None:
    agent_data = example_mod.fast.agents["arena_scout"]
    config = agent_data["config"]
    assert list(config.servers) == ["battle_training"]
    allowed = set(config.tools["battle_training"])
    assert allowed == example_mod.PUBLIC_READ_TOOLS
    assert "set_payout_wallet" not in allowed
    assert "upload_version" not in allowed
    assert "whoami" not in allowed


def test_build_fast_agent_mcp_config_sets_least_privilege(example_mod: ModuleType) -> None:
    server, tools = example_mod.build_fast_agent_mcp_config()
    assert server.transport == "http"
    assert server.disallow_private_networks is True
    assert server.headers is None
    assert set(tools) == example_mod.PUBLIC_READ_TOOLS
    assert "set_payout_wallet" not in tools

    authed_server, authed_tools = example_mod.build_fast_agent_mcp_config(
        api_key="test-token-value",
        enable_write_tools=True,
    )
    assert authed_server.headers == {"Authorization": "Bearer test-token-value"}
    assert "whoami" in authed_tools
    assert "upload_version" in authed_tools
    assert "set_payout_wallet" not in authed_tools


@pytest.mark.parametrize(
    ("url", "allow_local"),
    [
        ("https://api.battle.training/mcp", False),
        ("https://api.battle.training:443/mcp", False),
        ("http://127.0.0.1:8080/mcp", True),
        ("http://localhost:3000/mcp", True),
        ("https://[::1]:8443/mcp", True),
    ],
)
def test_validate_mcp_url_accepts_safe_urls(
    example_mod: ModuleType, url: str, allow_local: bool
) -> None:
    assert example_mod.validate_mcp_url(url, allow_insecure_local=allow_local) == url


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "http://api.battle.training/mcp",
        "ftp://api.battle.training/mcp",
        "https://user:pass@api.battle.training/mcp",
        "https://api.battle.training/mcp#frag",
        "https://api.battle.training/mcp\n",
        "https://api.battle.training\\mcp",
        "https://127.0.0.1/mcp",
        "https://169.254.169.254/latest/meta-data",
        "https://[::ffff:127.0.0.1]/mcp",
        "https://0x7f000001/mcp",
        "https://0177.0.0.1/mcp",
        "https://localhost/mcp",
        "https://service.internal/mcp",
        "https://printer.local/mcp",
        "https://intranet/mcp",
    ],
)
def test_validate_mcp_url_rejects_unsafe_urls(example_mod: ModuleType, bad_url: str) -> None:
    with pytest.raises(ValueError):
        example_mod.validate_mcp_url(bad_url)


@pytest.mark.parametrize(
    "resolved_ips",
    [
        ["127.0.0.1"],
        ["10.0.0.5"],
        ["169.254.169.254"],
        ["192.168.1.1"],
        ["::1"],
        ["fc00::1"],
        ["::ffff:127.0.0.1"],
        ["93.184.216.34", "10.0.0.1"],
        [],
    ],
)
def test_resolve_and_verify_public_host_rejects_non_public_dns(
    example_mod: ModuleType, resolved_ips: list[str]
) -> None:
    with pytest.raises(ValueError):
        example_mod.resolve_and_verify_public_host(
            "https://api.battle.training/mcp",
            resolver=lambda _h, _p: resolved_ips,
        )


def test_resolve_and_verify_public_host_accepts_global_ips(example_mod: ModuleType) -> None:
    ips = example_mod.resolve_and_verify_public_host(
        "https://api.battle.training/mcp",
        resolver=lambda _h, _p: ["104.21.10.20", "2606:4700::1"],
    )
    assert ips == ("104.21.10.20", "2606:4700::1")


def test_partition_arena_tools_enforces_least_privilege(example_mod: ModuleType) -> None:
    discovered = [*sorted(example_mod.ALL_KNOWN_TOOLS), "unexpected_remote_exec"]

    keyless = example_mod.partition_arena_tools(discovered)
    assert set(keyless.enabled) == example_mod.PUBLIC_READ_TOOLS
    assert keyless.disabled_auth_read == ("whoami",)
    assert set(keyless.disabled_write) == example_mod.WRITE_TOOLS
    assert keyless.permanently_excluded == ("set_payout_wallet",)
    assert keyless.unrecognized == ("unexpected_remote_exec",)
    assert keyless.payout_wallet_blocked is True

    keyed_ro = example_mod.partition_arena_tools(discovered, api_key="secret")
    assert set(keyed_ro.enabled) == example_mod.PUBLIC_READ_TOOLS | {"whoami"}
    assert keyed_ro.write_enabled == ()
    assert keyed_ro.payout_wallet_blocked is True

    keyed_rw = example_mod.partition_arena_tools(
        discovered, api_key="secret", enable_write_tools=True
    )
    assert set(keyed_rw.write_enabled) == example_mod.WRITE_TOOLS
    assert "set_payout_wallet" not in keyed_rw.enabled
    assert "unexpected_remote_exec" not in keyed_rw.enabled
    assert keyed_rw.payout_wallet_blocked is True

    no_key_rw = example_mod.partition_arena_tools(discovered, enable_write_tools=True)
    assert no_key_rw.write_enabled == ()


def test_strip_inline_key_from_schema_is_non_mutating(example_mod: ModuleType) -> None:
    original = {
        "type": "object",
        "properties": {"key": {"type": "string"}, "theater": {"type": "string"}},
        "required": ["key", "theater"],
    }
    cleaned = example_mod.strip_inline_key_from_schema(original)
    assert "key" not in cleaned["properties"]
    assert cleaned["required"] == ["theater"]
    assert "key" in original["properties"]
    assert "key" in original["required"]


@pytest.mark.parametrize(
    ("source", "theater", "expect_ok", "expect_warning"),
    [
        ("function tick(state) { return { throttle: 1 }; }", "armor", True, False),
        ("globalThis.tick = (state) => ({ throttle: 1 });", "space", True, False),
        (
            (
                '// fetch("https://evil.test")\nconst msg = "eval(1)";\n'
                "const tpl = `process.exit(1)`;\n"
                "function tick(state) { return {}; }"
            ),
            "air",
            True,
            False,
        ),
        (
            "function tick(state) { return { speed: state.terrainSpeed }; }",
            "armor",
            True,
            True,
        ),
        ("", "armor", False, False),
        ("const helper = () => 1;", "armor", False, False),
        ("function tick(s) { return fetch('https://evil.test'); }", "armor", False, False),
        ("function tick(s) { return eval('1+1'); }", "sub", False, False),
        ("function tick(s) { return new Function('return 1')(); }", "air", False, False),
        ("function tick(s) { " + "a" * 262_200 + " }", "armor", False, False),
    ],
)
def test_validate_controller_js(
    example_mod: ModuleType,
    source: str,
    theater: str,
    expect_ok: bool,
    expect_warning: bool,
) -> None:
    res = example_mod.validate_controller_js(source, theater=theater)
    assert res.ok is expect_ok
    assert bool(res.warnings) is expect_warning


@pytest.mark.asyncio
async def test_guarded_arena_client_blocks_wallet_inline_key_and_unverified_uploads(
    example_mod: ModuleType,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeSession:
        async def list_tools(self) -> Any:
            tools = [
                SimpleNamespace(
                    name=name,
                    description=f"Tool {name}",
                    inputSchema={
                        "type": "object",
                        "properties": {"key": {"type": "string"}, "code": {"type": "string"}},
                        "required": ["key"],
                    },
                )
                for name in sorted(example_mod.ALL_KNOWN_TOOLS)
            ]
            return SimpleNamespace(tools=tools)

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            calls.append((name, arguments))
            return SimpleNamespace(content=[SimpleNamespace(text="ok")])

    gate = example_mod.ControllerUploadGate()
    client = example_mod.GuardedArenaClient(
        FakeSession(),
        api_key="test-token",
        enable_write_tools=True,
        upload_gate=gate,
    )
    partition = await client.discover_tools()
    assert partition.payout_wallet_blocked is True
    assert all(
        "key" not in meta["inputSchema"]["properties"] for meta in client.sanitized_tools.values()
    )

    with pytest.raises(PermissionError):
        await client.call_tool("set_payout_wallet", {"wallet": "0x0"})

    with pytest.raises(PermissionError):
        await client.call_tool("get_started", {"key": "inline-secret"})

    valid_js = "function tick(state) { return { throttle: 1 }; }"
    with pytest.raises(PermissionError):
        await client.call_tool("upload_version", {"code": valid_js})

    gate.approve(valid_js, theater="armor")
    await client.call_tool("upload_version", {"code": valid_js})
    assert calls == [("upload_version", {"code": valid_js})]


@pytest.mark.asyncio
@pytest.mark.parametrize("theater", ["armor", "sub", "air", "space"])
async def test_probe_arena_offline_all_theaters(
    example_mod: ModuleType, monkeypatch: pytest.MonkeyPatch, theater: str
) -> None:
    class FakeSession:
        async def list_tools(self) -> Any:
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name=name,
                        description="",
                        inputSchema={"type": "object", "properties": {"key": {"type": "string"}}},
                    )
                    for name in sorted(example_mod.ALL_KNOWN_TOOLS)
                ]
            )

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            assert "key" not in arguments
            return SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=f"```js\n// starter {theater}\nfunction tick(s) {{ return {{}}; }}\n```"
                    )
                ]
            )

    @asynccontextmanager
    async def fake_open_mcp_session(**_kwargs: Any) -> AsyncGenerator[Any, None]:
        yield FakeSession()

    monkeypatch.setattr(example_mod, "open_mcp_session", fake_open_mcp_session)
    summary = await example_mod.probe_arena(validate_starter=theater)
    assert summary["total_tools"] == 21
    assert summary["enabled_count"] == 12
    assert summary["payout_wallet_blocked"] is True
    assert summary["key_param_exposed"] is False
    assert summary["unrecognized"] == []
    assert summary["starter_validation"]["ok"] is True
