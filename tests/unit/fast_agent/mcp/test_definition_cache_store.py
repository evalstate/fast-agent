from __future__ import annotations

import stat
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp.client.session import ClientSession
from mcp.shared.exceptions import MCPError
from mcp_types import (
    CallToolResult,
    Implementation,
    ListToolsResult,
    ServerCapabilities,
    TextContent,
    Tool,
)
from mcp_types.version import LATEST_MODERN_VERSION
from pydantic import SecretBytes, SecretStr

from fast_agent.cli.runtime.agent_setup import _add_cli_servers
from fast_agent.cli.runtime.request_builders import _materialize_startup_mcp_servers
from fast_agent.commands.context import CommandContext, StaticAgentProvider
from fast_agent.commands.handlers.mcp_runtime import _connect_server_config
from fast_agent.commands.handlers.tools import handle_list_tools
from fast_agent.config import (
    MCPDefaultsSettings,
    MCPServerAuthSettings,
    MCPServerSettings,
    MCPSettings,
    Settings,
)
from fast_agent.context import Context
from fast_agent.core.agent_card_loader import _optional_mcp_connect_fields
from fast_agent.core.agent_card_mcp_connect_validation import parse_mcp_connect_entries
from fast_agent.mcp.client_connection import MCPClientConnection
from fast_agent.mcp.connect_targets import (
    build_server_config_from_target,
    parse_connect_command_text,
)
from fast_agent.mcp.definition_cache_store import (
    CACHE_FORMAT_VERSION,
    MAX_PERSISTED_AGE_SECONDS,
    DefinitionCacheStore,
    PersistedDefinitionEntry,
    PersistedListEntry,
    PersistedServerInfo,
    definition_cache_key,
    definition_cache_label,
)
from fast_agent.mcp.definition_tags import (
    META_KNOWN_TAGS_KEY,
    META_PRIMITIVE_TAG_KEY,
    META_TAG_KEY,
    STALE_DEFINITIONS_ERROR_CODE,
    reset_active_prepared_tool_tags,
    set_active_prepared_tool_tags,
)
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.server_declaration import MCPServerDeclaration
from fast_agent.mcp_server_registry import ServerRegistry

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager


def _make_tool(
    name: str,
    *,
    primitive_tag: str | None = None,
    output_schema: dict[str, Any] | None = None,
) -> Tool:
    meta = {META_PRIMITIVE_TAG_KEY: primitive_tag} if primitive_tag is not None else None
    return Tool(
        name=name,
        description=f"Tool {name}",
        input_schema={"type": "object", "properties": {}},
        output_schema=output_schema,
        meta=meta,
    )


class _FakePersistentClient:
    def __init__(
        self,
        *,
        list_responses: list[ListToolsResult | Exception],
        call_responses: list[CallToolResult | Exception] | None = None,
        protocol_version: str = LATEST_MODERN_VERSION,
        server_info: Implementation | None = None,
    ) -> None:
        self._list_responses = list(list_responses)
        self._call_responses = list(call_responses or [])
        self.list_calls: list[dict[str, Any]] = []
        self.call_calls: list[dict[str, Any]] = []
        self.seeded_calls: list[tuple[list[Tool], bool]] = []
        self.protocol_version = protocol_version
        self.server_info = server_info or Implementation(name="demo-server", version="1.0.0")
        self.discover_result = None

    def seed_tool_listing(self, tools: list[Tool], *, complete: bool = True) -> None:
        self.seeded_calls.append((list(tools), complete))

    async def list_tools(self, **kwargs: Any) -> ListToolsResult:
        self.list_calls.append(dict(kwargs))
        item = (
            self._list_responses.pop(0)
            if len(self._list_responses) > 1
            else self._list_responses[0]
        )
        if isinstance(item, Exception):
            raise item
        return item

    async def list_prompts(self, **kwargs: Any) -> Any:
        del kwargs
        return SimpleNamespace(prompts=[])

    async def list_resources(self, **kwargs: Any) -> Any:
        del kwargs
        return SimpleNamespace(resources=[])

    async def call_tool(self, **kwargs: Any) -> CallToolResult:
        self.call_calls.append(dict(kwargs))
        if len(self._call_responses) > 1:
            item = self._call_responses.pop(0)
        elif self._call_responses:
            item = self._call_responses[0]
        else:
            return CallToolResult(content=[TextContent(type="text", text="ok")])
        if isinstance(item, Exception):
            raise item
        return item


class _FakeConnectionManager:
    def __init__(
        self,
        clients: dict[str, _FakePersistentClient],
        *,
        oauth_active: dict[str, bool] | None = None,
    ) -> None:
        self.running_servers = {
            name: SimpleNamespace(client=client) for name, client in clients.items()
        }
        self._server_oauth_active: dict[str, bool] = dict(oauth_active or {})

    async def get_server(
        self, server_name: str, callback_runtime: Any, **kwargs: Any
    ) -> SimpleNamespace:
        del callback_runtime, kwargs
        return self.running_servers[server_name]

    async def disconnect_server(self, server_name: str) -> None:
        self.running_servers.pop(server_name, None)

    def should_retry_server_with_oauth(self, server_name: str, exc: Exception) -> bool:
        del server_name, exc
        return False


async def _attach_aggregator_with_home(
    *,
    home_dir: Path,
    server_configs: dict[str, MCPServerSettings],
    clients: dict[str, _FakePersistentClient],
    no_home: bool = False,
    allow_disk_hydration: bool = True,
) -> MCPAggregator:
    settings = Settings(home=str(home_dir))
    settings._fast_agent_no_home = no_home
    registry = ServerRegistry()
    for name, cfg in server_configs.items():
        registry.registry[name] = cfg
        registry.set_server_capabilities(name, ServerCapabilities(tools={}))  # type: ignore[arg-type]
    context = Context(config=settings, server_registry=registry)
    agg = MCPAggregator(
        server_names=list(server_configs.keys()),
        connection_persistence=True,
        context=context,
    )
    agg._persistent_connection_manager = cast(
        "MCPConnectionManager", _FakeConnectionManager(clients)
    )
    agg.initialized = True
    for name, cfg in server_configs.items():
        agg._attachment_configs[name] = cfg
        discovery = await agg._discover_server_attachment(
            name,
            allow_disk_hydration=allow_disk_hydration,
        )
        await agg._commit_server_attachment(name, discovery)
    return agg


# ---------------------------------------------------------------------------
# 1. Canonical key tests
# ---------------------------------------------------------------------------


def test_canonical_key_shared_across_config_card_and_live_connect() -> None:
    salt = b"s" * 32
    url = "https://example.com/mcp?bouquet=ptc"

    # 1. fastagent.config.yaml named server ("hf")
    from_config = MCPSettings.model_validate(
        {
            "servers": {
                "hf": {
                    "url": url,
                    "access_token": "tok-123",
                    "protocol_mode": "modern",
                    "read_timeout_seconds": 15,
                    "include_instructions": False,
                }
            }
        }
    ).servers["hf"]

    # 2. Agent card mcp_connect target ("card-abc-hf")
    card_decl = MCPServerDeclaration.from_source(
        name="card-abc-hf",
        source={"target": url, "access_token": "tok-123"},
        source_path="mcp_connect[0]",
    )
    from_card = card_decl.materialize(source_path="mcp_connect[0]")

    # 3. Live /mcp connect ("huggingface")
    from_connect = build_server_config_from_target(
        url,
        server_name="huggingface",
        auth_token="tok-123",
    ).settings

    key_config = definition_cache_key(from_config, salt=salt)
    key_card = definition_cache_key(from_card, salt=salt)
    key_connect = definition_cache_key(from_connect, salt=salt)

    assert key_config is not None
    assert key_config == key_card == key_connect


def test_canonical_key_distinguishes_token_query_headers_and_env() -> None:
    salt = b"k" * 32
    base = MCPServerSettings(
        name="a",
        url="https://example.com/mcp?bouquet=ptc",
        access_token="tok-one",
        headers={"X-Tenant": "acme"},
    )
    diff_token = MCPServerSettings(
        name="a",
        url="https://example.com/mcp?bouquet=ptc",
        access_token="tok-two",
        headers={"X-Tenant": "acme"},
    )
    diff_query = MCPServerSettings(
        name="a",
        url="https://example.com/mcp?bouquet=search",
        access_token="tok-one",
        headers={"X-Tenant": "acme"},
    )
    diff_header = MCPServerSettings(
        name="a",
        url="https://example.com/mcp?bouquet=ptc",
        access_token="tok-one",
        headers={"X-Tenant": "other"},
    )

    k_base = definition_cache_key(base, salt=salt)
    assert k_base is not None
    assert k_base != definition_cache_key(diff_token, salt=salt)
    assert k_base != definition_cache_key(diff_query, salt=salt)
    assert k_base != definition_cache_key(diff_header, salt=salt)

    # SecretStr / SecretBytes in stdio env must unwrap before hashing (never collide)
    stdio_a = MCPServerSettings.model_construct(
        name="s",
        transport="stdio",
        command="uvx",
        args=["demo"],
        env={"API_KEY": SecretStr("secret-alpha"), "RAW": SecretBytes(b"bytes-1")},  # type: ignore[dict-item]
    )
    stdio_b = MCPServerSettings.model_construct(
        name="s",
        transport="stdio",
        command="uvx",
        args=["demo"],
        env={"API_KEY": SecretStr("secret-beta"), "RAW": SecretBytes(b"bytes-1")},  # type: ignore[dict-item]
    )
    assert definition_cache_key(stdio_a, salt=salt) != definition_cache_key(stdio_b, salt=salt)


def test_canonical_key_oauth_stable_across_names_and_token_rotation() -> None:
    salt = b"o" * 32
    cfg_a = MCPServerSettings(
        name="first",
        url="https://oauth.example.com/mcp",
        auth=MCPServerAuthSettings(oauth=True),
    )
    cfg_b = MCPServerSettings(
        name="second",
        url="https://oauth.example.com/mcp",
        auth=MCPServerAuthSettings(oauth=True),
    )
    cfg_no_auth = MCPServerSettings(
        name="first",
        url="https://oauth.example.com/mcp",
    )

    key_a = definition_cache_key(cfg_a, salt=salt)
    key_b = definition_cache_key(cfg_b, salt=salt)
    key_no_auth = definition_cache_key(cfg_no_auth, salt=salt)

    assert key_a is not None
    assert key_a == key_b
    assert key_a != key_no_auth


def test_mcp_defaults_definition_cache_applied_to_all_three_entry_points() -> None:
    # 1. fastagent.config.yaml (explicit and target shorthand)
    mcp_settings = MCPSettings.model_validate(
        {
            "defaults": {"definition_cache": False},
            "servers": {
                "named": {"url": "https://example.com/mcp"},
                "shorthand": {"target": "https://example.com/mcp"},
                "override_on": {"url": "https://example.com/mcp", "definition_cache": True},
            },
        }
    )
    assert mcp_settings.servers["named"].definition_cache is False
    assert mcp_settings.servers["shorthand"].definition_cache is False
    assert mcp_settings.servers["override_on"].definition_cache is True

    # 2. Agent card mcp_connect declaration
    card_decl = MCPServerDeclaration.from_source(
        name="card-target",
        source={"target": "https://example.com/mcp"},
        source_path="mcp_connect[0]",
    )
    card_server = card_decl.materialize(
        source_path="mcp_connect[0]",
        defaults=mcp_settings.defaults.model_dump(),
    )
    assert card_server.definition_cache is False

    # 3. Live /mcp connect
    settings = Settings(mcp=MCPSettings(defaults=MCPDefaultsSettings(definition_cache=False)))
    ctx = CommandContext(
        agent_provider=StaticAgentProvider({}),
        current_agent_name="agent",
        io=cast("Any", SimpleNamespace()),
        settings=settings,
    )
    parsed = parse_connect_command_text("https://example.com/mcp")
    _name, live_cfg = _connect_server_config(ctx=ctx, parsed=parsed)
    assert live_cfg is not None
    assert live_cfg.definition_cache is False


# ---------------------------------------------------------------------------
# 2. Zero secret leakage, permissions, corruption/version/expiry
# ---------------------------------------------------------------------------


def test_store_zero_secret_leakage_and_file_permissions(tmp_path: Path) -> None:
    store = DefinitionCacheStore(tmp_path / "mcp-tools")
    cfg = MCPServerSettings(
        name="secret-srv",
        url="https://alice:super-secret-pass@example.com/mcp?bouquet=secret-query-val",
        access_token="bearer-top-secret-token",
        headers={"X-Custom-Secret": "header-secret-value"},
    )
    key = store.key_for(cfg)
    assert key is not None

    entry = PersistedDefinitionEntry(
        version=CACHE_FORMAT_VERSION,
        key=key,
        label=definition_cache_label(cfg),
        protocol_version=LATEST_MODERN_VERSION,
        server_info=PersistedServerInfo(name="demo", version="1.0"),
        saved_at=time.time(),
        lists={
            "tools/list": PersistedListEntry(
                tag="sha256:abc123",
                ttl_ms=300_000,
                cache_scope="private",
                items=[
                    _make_tool("ping", primitive_tag="sha256:p1").model_dump(
                        mode="json", by_alias=True, exclude_none=True
                    )
                ],
            )
        },
    )
    assert store.save(entry) is True

    entry_path = store.cache_dir / f"{key}.json"
    salt_path = store.cache_dir / ".salt"
    assert entry_path.exists()
    assert salt_path.exists()

    assert stat.S_IMODE(entry_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(salt_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.cache_dir.stat().st_mode) == 0o700

    raw_text = entry_path.read_text(encoding="utf-8")
    for secret in (
        "alice",
        "super-secret-pass",
        "secret-query-val",
        "bearer-top-secret-token",
        "header-secret-value",
    ):
        assert secret not in raw_text
        assert secret not in entry_path.name


def test_store_rejects_corrupt_wrong_version_and_expired_entries(tmp_path: Path) -> None:
    store = DefinitionCacheStore(tmp_path / "mcp-tools")
    cfg = MCPServerSettings(name="srv", url="https://example.com/mcp")
    key = store.key_for(cfg)
    assert key is not None
    entry_path = store.cache_dir / f"{key}.json"

    # Corrupt JSON
    entry_path.write_text("{not-json", encoding="utf-8")
    assert store.load(key) is None

    # Wrong version
    now = time.time()
    bad_ver = PersistedDefinitionEntry(
        version=99,
        key=key,
        label="https://example.com/mcp",
        saved_at=now,
        lists={},
    )
    assert store.save(bad_ver) is True
    assert store.load(key, now=now) is None

    # Expired (> 7 days)
    old_entry = PersistedDefinitionEntry(
        version=CACHE_FORMAT_VERSION,
        key=key,
        label="https://example.com/mcp",
        saved_at=now - MAX_PERSISTED_AGE_SECONDS - 10,
        lists={},
    )
    assert store.save(old_entry) is True
    assert store.load(key, now=now) is None


# ---------------------------------------------------------------------------
# 3. --no-home, auth.forward, and provider management guards
# ---------------------------------------------------------------------------


def test_guards_disable_persistence_for_no_home_auth_forward_and_provider() -> None:
    no_home_settings = Settings()
    no_home_settings._fast_agent_no_home = True
    assert DefinitionCacheStore.from_settings(no_home_settings) is None

    normal_cfg = MCPServerSettings(name="demo", url="https://example.com/mcp")
    assert definition_cache_key(normal_cfg, settings=no_home_settings) is None

    forwarded_cfg = MCPServerSettings(
        name="hf",
        url="https://huggingface.co/mcp",
        auth=MCPServerAuthSettings(forward="huggingface"),
    )
    assert definition_cache_key(forwarded_cfg) is None

    provider_cfg = MCPServerSettings(
        name="remote",
        management="provider",
        url="https://example.com/mcp",
    )
    assert definition_cache_key(provider_cfg) is None


# ---------------------------------------------------------------------------
# 4. Hydrated attach, SDK session seeding, and first call tags
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_client_connection_seed_tool_listing_populates_sdk_session_without_list_tools() -> (
    None
):
    session = ClientSession.__new__(ClientSession)
    session._negotiated_version = LATEST_MODERN_VERSION
    session._x_mcp_header_maps = {}
    session._tool_output_schemas = {}
    session._tool_output_validators = {}

    list_tools_called = False

    async def _fail_list_tools(*args: Any, **kwargs: Any) -> ListToolsResult:
        nonlocal list_tools_called
        list_tools_called = True
        raise AssertionError("validate_tool_result should not fire a hidden tools/list")

    session.list_tools = _fail_list_tools  # type: ignore[method-assign]

    conn = MCPClientConnection.__new__(MCPClientConnection)
    conn.client = cast("Any", SimpleNamespace(session=session))

    seeded_tool = _make_tool(
        "search",
        primitive_tag="sha256:p_search",
        output_schema={
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"],
        },
    )
    conn.seed_tool_listing([seeded_tool], complete=True)

    assert "search" in session._tool_output_schemas
    await session.validate_tool_result(
        "search",
        CallToolResult(content=[], structured_content={"count": 3}),
    )
    assert list_tools_called is False


@pytest.mark.asyncio
async def test_hydrated_attach_skips_list_tools_seeds_session_and_sends_tags(
    tmp_path: Path,
) -> None:
    server_cfg = MCPServerSettings(name="demo", url="https://example.com/mcp")
    tool_v1 = _make_tool("alpha", primitive_tag="sha256:p_v1")

    # Cold attach populates disk cache
    cold_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[tool_v1],
                meta={META_TAG_KEY: "sha256:list_v1"},
                ttl_ms=300_000,
                cache_scope="private",
            )
        ]
    )
    await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": cold_client},
    )
    assert len(cold_client.list_calls) == 1

    # Warm attach hydrates from disk without calling list_tools
    warm_client = _FakePersistentClient(
        list_responses=[AssertionError("wire tools/list must not be called on hydrated attach")],
        call_responses=[CallToolResult(content=[TextContent(type="text", text="ok")])],
    )
    agg2 = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": warm_client},
    )
    assert len(warm_client.list_calls) == 0
    assert len(warm_client.seeded_calls) == 1
    seeded_tools, complete = warm_client.seeded_calls[0]
    assert complete is True
    assert [t.name for t in seeded_tools] == ["alpha"]

    states = {s.server_name: s for s in agg2.get_tool_cache_states()}
    assert states["demo"].last_event == "hydrated"
    assert states["demo"].list_tag == "sha256:list_v1"

    # First tools/call sends knownTags + primitiveTag
    _tools, prepared_tags = await agg2.list_tools_with_prepared_tags()
    token = set_active_prepared_tool_tags(prepared_tags)
    try:
        await agg2.call_tool("demo__alpha", arguments={})
    finally:
        reset_active_prepared_tool_tags(token)

    assert len(warm_client.call_calls) == 1
    sent_meta = warm_client.call_calls[0]["meta"]
    assert sent_meta[META_KNOWN_TAGS_KEY] == {"tools/list": "sha256:list_v1"}
    assert sent_meta[META_PRIMITIVE_TAG_KEY] == "sha256:p_v1"


# ---------------------------------------------------------------------------
# 5. Stale hydrated call (-32987) refreshes and overwrites disk entry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_stale_hydrated_call_refreshes_and_overwrites_disk_entry(tmp_path: Path) -> None:
    server_cfg = MCPServerSettings(name="demo", url="https://example.com/mcp")
    cold_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p_v1")],
                meta={META_TAG_KEY: "sha256:list_v1"},
                ttl_ms=300_000,
            )
        ]
    )
    await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": cold_client},
    )

    stale_error = MCPError(
        code=STALE_DEFINITIONS_ERROR_CODE,
        message="Stale tool definitions",
        data={"staleTags": {"tools/list": "sha256:list_v2"}},
    )
    warm_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p_v2")],
                meta={META_TAG_KEY: "sha256:list_v2"},
                ttl_ms=300_000,
            )
        ],
        call_responses=[stale_error],
    )
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": warm_client},
    )
    assert len(warm_client.list_calls) == 0

    _tools, prepared_tags = await agg.list_tools_with_prepared_tags()
    token = set_active_prepared_tool_tags(prepared_tags)
    try:
        result = await agg.call_tool("demo__alpha", arguments={})
    finally:
        reset_active_prepared_tool_tags(token)

    assert result.is_error is True
    assert len(warm_client.list_calls) == 1

    store = DefinitionCacheStore(tmp_path / "cache" / "mcp-tools")
    key = store.lookup_key(server_cfg)
    assert key is not None
    persisted = store.load(key)
    assert persisted is not None
    assert persisted.lists["tools/list"].tag == "sha256:list_v2"


# ---------------------------------------------------------------------------
# 6. Mismatched protocol_version or server_info falls back to live tools/list
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mismatched_protocol_version_or_server_info_falls_back_to_live(
    tmp_path: Path,
) -> None:
    server_cfg = MCPServerSettings(name="demo", url="https://example.com/mcp")
    cold_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p_v1")],
                meta={META_TAG_KEY: "sha256:list_v1"},
            )
        ],
        protocol_version=LATEST_MODERN_VERSION,
        server_info=Implementation(name="demo-server", version="1.0.0"),
    )
    await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": cold_client},
    )

    # Protocol version mismatch -> falls back to live tools/list
    mismatch_proto_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p_v1")],
                meta={META_TAG_KEY: "sha256:list_v1"},
            )
        ],
        protocol_version="2025-11-25",
        server_info=Implementation(name="demo-server", version="1.0.0"),
    )
    agg_proto = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": mismatch_proto_client},
    )
    assert len(mismatch_proto_client.list_calls) == 1
    assert agg_proto.get_tool_cache_states()[0].last_event == "attached"

    # Server info version mismatch -> falls back to live tools/list
    mismatch_info_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p_v2")],
                meta={META_TAG_KEY: "sha256:list_v2"},
            )
        ],
        protocol_version="2025-11-25",
        server_info=Implementation(name="demo-server", version="2.0.0"),
    )
    agg_info = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": mismatch_info_client},
    )
    assert len(mismatch_info_client.list_calls) == 1
    assert agg_info.get_tool_cache_states()[0].last_event == "attached"


# ---------------------------------------------------------------------------
# 7. Untagged server writes nothing; dropping tags deletes old file
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_untagged_writes_nothing_and_dropping_tags_deletes_old_file(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache" / "mcp-tools"
    untagged_cfg = MCPServerSettings(name="untagged", url="https://untagged.example.com/mcp")
    untagged_client = _FakePersistentClient(
        list_responses=[ListToolsResult(tools=[_make_tool("plain")])]
    )
    await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"untagged": untagged_cfg},
        clients={"untagged": untagged_client},
    )
    assert not cache_dir.exists()

    # Tagged server writes a file, then stops emitting tags on refresh -> file deleted
    tagged_cfg = MCPServerSettings(name="tagged", url="https://tagged.example.com/mcp")
    tagged_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p1")],
                meta={META_TAG_KEY: "sha256:list_1"},
            ),
            ListToolsResult(tools=[_make_tool("alpha")]),
        ]
    )
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"tagged": tagged_cfg},
        clients={"tagged": tagged_client},
    )
    store = DefinitionCacheStore(cache_dir)
    key = store.lookup_key(tagged_cfg)
    assert key is not None
    assert (cache_dir / f"{key}.json").exists()

    await agg.refresh_tool_cache("tagged")
    assert not (cache_dir / f"{key}.json").exists()


# ---------------------------------------------------------------------------
# 8. definition_cache: false reads/writes nothing and pins bypass mode
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_definition_cache_false_skips_disk_and_pins_bypass_mode(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache" / "mcp-tools"
    disabled_cfg = MCPServerSettings(
        name="nocache",
        url="https://nocache.example.com/mcp",
        definition_cache=False,
    )
    client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p1")],
                meta={META_TAG_KEY: "sha256:list_1"},
            )
        ]
    )
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"nocache": disabled_cfg},
        clients={"nocache": client},
    )
    assert not cache_dir.exists()
    state = agg.get_tool_cache_states()[0]
    assert state.mode == "bypass"
    assert state.mode_explicit is True

    # User can still override mode at runtime
    updated = await agg.set_tool_cache_mode("optimistic", "nocache")
    assert updated[0].mode == "optimistic"
    assert updated[0].mode_explicit is True


# ---------------------------------------------------------------------------
# 9. Review follow-up: auth partition, AgentCard/CLI, origin label, non-UTF8,
#    truthful clear, and nonpersistent connections
# ---------------------------------------------------------------------------


def test_auth_partition_separates_userinfo_dual_hf_headers_and_effective_oauth() -> None:
    salt = b"a" * 32

    # Basic-auth userinfo separation
    user_alice = MCPServerSettings(name="a", url="https://alice:pw1@example.com/mcp")
    user_bob = MCPServerSettings(name="a", url="https://bob:pw2@example.com/mcp")
    user_anon = MCPServerSettings(name="a", url="https://example.com/mcp")
    k_alice = definition_cache_key(user_alice, salt=salt)
    k_bob = definition_cache_key(user_bob, salt=salt)
    k_anon = definition_cache_key(user_anon, salt=salt)
    assert k_alice is not None and k_bob is not None and k_anon is not None
    assert len({k_alice, k_bob, k_anon}) == 3

    # Authorization + X-HF-Authorization both hashed independently on HF Spaces
    space_1 = MCPServerSettings(
        name="sp",
        url="https://demo-space.hf.space/mcp",
        headers={
            "Authorization": "Bearer app-tok",
            "X-HF-Authorization": "Bearer hf-tok-1",
        },
    )
    space_2 = MCPServerSettings(
        name="sp",
        url="https://demo-space.hf.space/mcp",
        headers={
            "Authorization": "Bearer app-tok",
            "X-HF-Authorization": "Bearer hf-tok-2",
        },
    )
    assert definition_cache_key(space_1, salt=salt) != definition_cache_key(space_2, salt=salt)

    # Effective OAuth vs anonymous separation (e.g. --oauth / 401 escalation vs --no-oauth)
    plain = MCPServerSettings(name="srv", url="https://example.com/mcp")
    assert definition_cache_key(plain, salt=salt, oauth_active=True) != definition_cache_key(
        plain, salt=salt, oauth_active=False
    )


@pytest.mark.asyncio
async def test_aggregator_oauth_escalation_does_not_hydrate_anonymous_cache(
    tmp_path: Path,
) -> None:
    server_cfg = MCPServerSettings(name="demo", url="https://example.com/mcp")

    # Anonymous attach writes anonymous partition
    anon_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("public_tool", primitive_tag="sha256:p_pub")],
                meta={META_TAG_KEY: "sha256:list_pub"},
            )
        ]
    )
    agg_anon = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": anon_client},
    )
    assert len(anon_client.list_calls) == 1
    assert agg_anon.get_tool_cache_states()[0].list_tag == "sha256:list_pub"

    # OAuth-active connection (e.g. --oauth or 401 escalation) must NOT hydrate anonymous entry
    oauth_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("private_tool", primitive_tag="sha256:p_priv")],
                meta={META_TAG_KEY: "sha256:list_priv"},
            )
        ]
    )
    settings = Settings(home=str(tmp_path))
    registry = ServerRegistry()
    registry.registry["demo"] = server_cfg
    registry.set_server_capabilities("demo", ServerCapabilities(tools={}))  # type: ignore[arg-type]
    agg_oauth = MCPAggregator(
        server_names=["demo"],
        connection_persistence=True,
        context=Context(config=settings, server_registry=registry),
    )
    fake_mgr = _FakeConnectionManager({"demo": oauth_client}, oauth_active={"demo": True})
    agg_oauth._persistent_connection_manager = cast("MCPConnectionManager", fake_mgr)
    agg_oauth.initialized = True
    agg_oauth._attachment_configs["demo"] = server_cfg
    discovery = await agg_oauth._discover_server_attachment("demo", allow_disk_hydration=True)
    await agg_oauth._commit_server_attachment("demo", discovery)

    assert len(oauth_client.list_calls) == 1
    assert agg_oauth.get_tool_cache_states()[0].last_event == "attached"
    assert agg_oauth.get_tool_cache_states()[0].list_tag == "sha256:list_priv"


@pytest.mark.asyncio
async def test_agent_card_parser_round_trip_and_cli_startup_default_propagation() -> None:
    from fast_agent.core.core_app import Core

    # Real AgentCard parser + serializer + materialize round-trip
    parsed = parse_mcp_connect_entries(
        {"demo": {"target": "https://example.com/mcp", "definition_cache": False}}
    )
    assert parsed.errors == []
    assert len(parsed.entries) == 1
    entry = parsed.entries[0]
    assert entry.definition_cache is False
    assert _optional_mcp_connect_fields(entry)["definition_cache"] is False
    materialized = entry.materialize(source_path="mcp_connect.demo")
    assert materialized.definition_cache is False

    # Fresh uninitialized Core with mcp.defaults.definition_cache=False + CLI startup target
    mcp_merge = _materialize_startup_mcp_servers(
        server_list=None,
        urls=["https://example.com/mcp"],
        auth=None,
        client_metadata_url=None,
        stdio_commands=None,
        protocol_mode=None,
    )
    assert mcp_merge.servers is not None
    core = Core(
        settings=Settings(mcp=MCPSettings(defaults=MCPDefaultsSettings(definition_cache=False)))
    )
    fake_fast = SimpleNamespace(app=core)
    fake_request = SimpleNamespace(
        startup_mcp_servers=mcp_merge.servers,
        mcp_startup_notices=(),
        mode="interactive",
    )
    try:
        await _add_cli_servers(fake_fast, cast("Any", fake_request))
        server_registry = core.context.server_registry
        assert server_registry is not None
        for server_name in mcp_merge.servers:
            registered_cfg = server_registry.get_server_config(server_name)
            assert registered_cfg is not None
            assert registered_cfg.definition_cache is False
    finally:
        await core.cleanup()


def test_origin_only_label_omits_capability_url_secret_path(tmp_path: Path) -> None:
    store = DefinitionCacheStore(tmp_path / "mcp-tools")
    cfg = MCPServerSettings(
        name="webhook",
        url="https://alice:pw@example.com:8443/super-secret-path-token/mcp?bouquet=val#frag",
    )
    label = definition_cache_label(cfg)
    assert label == "https://example.com:8443"

    key = store.key_for(cfg)
    assert key is not None
    entry = PersistedDefinitionEntry(
        version=CACHE_FORMAT_VERSION,
        key=key,
        label=label,
        saved_at=time.time(),
        lists={},
    )
    assert store.save(entry) is True
    raw = (store.cache_dir / f"{key}.json").read_text(encoding="utf-8")
    assert "super-secret-path-token" not in raw
    assert "alice" not in raw
    assert "bouquet" not in raw


@pytest.mark.asyncio
async def test_non_utf8_cache_file_returns_miss_and_falls_back_to_live(tmp_path: Path) -> None:
    server_cfg = MCPServerSettings(name="demo", url="https://example.com/mcp")
    store = DefinitionCacheStore(tmp_path / "cache" / "mcp-tools")
    key = store.key_for(server_cfg)
    assert key is not None
    (store.cache_dir / f"{key}.json").write_bytes(b"\xff")

    assert store.load(key) is None

    live_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p1")],
                meta={META_TAG_KEY: "sha256:list_1"},
            )
        ]
    )
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": live_client},
    )
    assert len(live_client.list_calls) == 1
    assert agg.get_tool_cache_states()[0].last_event == "attached"


@pytest.mark.asyncio
async def test_clear_surfaces_unlink_failure_honestly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_cfg = MCPServerSettings(name="demo", url="https://example.com/mcp")
    client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p1")],
                meta={META_TAG_KEY: "sha256:list_1"},
            )
        ]
    )
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": client},
    )

    def _raise_perm(self: Path, missing_ok: bool = False) -> None:
        del self, missing_ok
        raise PermissionError("read-only cache directory")

    monkeypatch.setattr(type(tmp_path), "unlink", _raise_perm)

    with pytest.raises(RuntimeError, match="Failed to clear persisted tool cache"):
        await agg.clear_tool_cache("demo")
    assert agg.get_tool_cache_states()[0].last_event == "attached"

    # /tools cache clear surfaces warning instead of claiming success
    agent = SimpleNamespace(name="main", aggregator=agg)
    ctx = CommandContext(
        agent_provider=StaticAgentProvider({"main": cast("Any", agent)}),
        current_agent_name="main",
        io=cast("Any", SimpleNamespace()),
        settings=Settings(home=str(tmp_path)),
    )
    outcome = await handle_list_tools(ctx, agent_name="main", argument="cache clear demo")
    assert any(
        m.channel == "warning" and "Failed to clear" in str(m.text) for m in outcome.messages
    )


@pytest.mark.asyncio
async def test_nonpersistent_connection_skips_disk_writes(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache" / "mcp-tools"
    server_cfg = MCPServerSettings(name="demo", url="https://example.com/mcp")
    settings = Settings(home=str(tmp_path))
    registry = ServerRegistry()
    registry.registry["demo"] = server_cfg
    agg = MCPAggregator(
        server_names=["demo"],
        connection_persistence=False,
        context=Context(config=settings, server_registry=registry),
    )
    agg._attachment_configs["demo"] = server_cfg
    from fast_agent.mcp.mcp_aggregator import _FetchedServerTools

    agg._persist_server_tools_snapshot(
        "demo",
        _FetchedServerTools(
            tools=[_make_tool("alpha", primitive_tag="sha256:p1")],
            list_tag="sha256:list_1",
        ),
    )
    assert not cache_dir.exists()
