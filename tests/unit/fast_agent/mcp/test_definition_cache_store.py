from __future__ import annotations

import asyncio
import stat
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from mcp_types import (
    Implementation,
    ListToolsResult,
    ServerCapabilities,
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
from fast_agent.mcp.definition_tags import META_PRIMITIVE_TAG_KEY
from fast_agent.mcp.mcp_aggregator import MCPAggregator
from fast_agent.mcp.server_declaration import MCPServerDeclaration
from fast_agent.mcp_server_registry import ServerRegistry
from tests.support.mcp_lifecycle import seed_attachment

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager


def _make_tool(
    name: str,
    *,
    primitive_tag: str | None = None,
) -> Tool:
    meta = {META_PRIMITIVE_TAG_KEY: primitive_tag} if primitive_tag is not None else None
    return Tool(
        name=name,
        description=f"Tool {name}",
        input_schema={"type": "object", "properties": {}},
        meta=meta,
    )


class _FakePersistentClient:
    def __init__(
        self,
        *,
        list_responses: list[ListToolsResult | Exception],
        protocol_version: str = LATEST_MODERN_VERSION,
        server_info: Implementation | None = None,
    ) -> None:
        self.connection_token = object()
        self._list_responses = list(list_responses)
        self.list_calls: list[dict[str, Any]] = []
        self.seeded_calls: list[tuple[list[Tool], bool]] = []
        self.protocol_version = protocol_version
        self.server_info = server_info or Implementation(name="demo-server", version="1.0.0")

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


class _FakeConnectionManager:
    def __init__(
        self,
        clients: dict[str, _FakePersistentClient],
        server_configs: dict[str, MCPServerSettings],
        *,
        oauth_active: dict[str, bool] | None = None,
    ) -> None:
        self.running_servers = {
            name: SimpleNamespace(
                client=client,
                is_healthy=lambda: True,
                server_config=server_configs[name],
                _initialized_event=SimpleNamespace(is_set=lambda: True),
                _error_message=None,
            )
            for name, client in clients.items()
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
    oauth_active: dict[str, bool] | None = None,
) -> MCPAggregator:
    settings = Settings(home=str(home_dir))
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
        "MCPConnectionManager",
        _FakeConnectionManager(clients, server_configs, oauth_active=oauth_active),
    )
    agg.initialized = True
    for name, cfg in server_configs.items():
        agg._servers.begin(name, cfg)
        discovery = await agg._discover_server_attachment(
            name,
            allow_disk_hydration=True,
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
            "defaults": {"definition_cache": False, "zero_ttl_policy": "turn"},
            "servers": {
                "named": {"url": "https://example.com/mcp"},
                "shorthand": {"target": "https://example.com/mcp"},
                "override_on": {
                    "url": "https://example.com/mcp",
                    "definition_cache": True,
                    "zero_ttl_policy": "step",
                },
            },
        }
    )
    assert mcp_settings.servers["named"].definition_cache is False
    assert mcp_settings.servers["shorthand"].definition_cache is False
    assert mcp_settings.servers["override_on"].definition_cache is True
    assert mcp_settings.servers["named"].zero_ttl_policy == "turn"
    assert mcp_settings.servers["shorthand"].zero_ttl_policy == "turn"
    assert mcp_settings.servers["override_on"].zero_ttl_policy == "step"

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
    assert card_server.zero_ttl_policy == "turn"

    # 3. Live /mcp connect
    settings = Settings(
        mcp=MCPSettings(
            defaults=MCPDefaultsSettings(definition_cache=False, zero_ttl_policy="turn")
        )
    )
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
    assert live_cfg.zero_ttl_policy == "turn"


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
        version=1,  # Pre-primitive-only disk format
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
# 4. Persisted TTL preservation and expiry on hydration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tags", "ttl_ms", "cursor"),
    [
        pytest.param([], 60_000, None, id="empty"),
        pytest.param(["v2", None], 60_000, None, id="partly-tagged"),
        pytest.param(["bad tag"], 60_000, None, id="malformed-tag"),
        pytest.param(["v2"], 60_000, "page-2", id="partial-page"),
        pytest.param(["v2"], 0, None, id="zero-ttl"),
        pytest.param(["v2"], None, None, id="missing-ttl"),
    ],
)
async def test_ineligible_refresh_removes_previous_disk_snapshot(
    tmp_path: Path, tags: list[str | None], ttl_ms: int | None, cursor: str | None
) -> None:
    config = MCPServerSettings(name="demo", url="https://example.com/mcp")
    initial = ListToolsResult(tools=[_make_tool("tool0", primitive_tag="v1")], ttl_ms=60_000)
    replacement = ListToolsResult(
        tools=[_make_tool(f"tool{i}", primitive_tag=tag) for i, tag in enumerate(tags)],
        next_cursor=cursor,
    )
    if ttl_ms is not None:
        replacement.ttl_ms = ttl_ms
    client = _FakePersistentClient(list_responses=[initial, replacement])
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path, server_configs={"demo": config}, clients={"demo": client}
    )
    store = DefinitionCacheStore(tmp_path / "cache" / "mcp-tools")
    key = store.lookup_key(config)
    assert key is not None and store.load(key) is not None

    refreshed = await agg.refresh_tool_cache("demo")

    assert refreshed[0].ok
    assert store.load(key) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("age", [100, 301])
async def test_hydrated_tag_does_not_reset_or_extend_ttl(tmp_path: Path, age: int) -> None:
    config = MCPServerSettings(name="demo", url="https://example.com/mcp")
    listing = ListToolsResult(
        tools=[
            _make_tool("alpha", primitive_tag="opaque"),
            _make_tool("beta", primitive_tag="v1:beta"),
        ],
        ttl_ms=300_000,
        cache_scope="private",
    )
    await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": config},
        clients={"demo": _FakePersistentClient(list_responses=[listing])},
    )
    store = DefinitionCacheStore(tmp_path / "cache" / "mcp-tools")
    key = store.lookup_key(config)
    assert key is not None
    entry = store.load(key)
    assert entry is not None
    store.save(entry.model_copy(update={"saved_at": time.time() - age}))

    session = _FakePersistentClient(list_responses=[listing])
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path, server_configs={"demo": config}, clients={"demo": session}
    )
    state = agg.get_tool_cache_states()[0]
    assert state.expires_at is not None
    if age < 300:
        assert not session.list_calls
        assert session.seeded_calls == [(listing.tools, True)]
        prepared = agg.snapshot_prepared_tool_tags()
        assert prepared["demo__alpha"].primitive_tag == "opaque"
        assert prepared["demo__beta"].primitive_tag == "v1:beta"
        assert 190 < state.expires_at - time.monotonic() <= 200
    else:
        assert not session.seeded_calls
        assert len(session.list_calls) == 1
        assert 290 < state.expires_at - time.monotonic() <= 300


# ---------------------------------------------------------------------------
# 5. Mismatched protocol_version or server_info falls back to live tools/list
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
                ttl_ms=60_000,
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
                ttl_ms=60_000,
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
                ttl_ms=60_000,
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
# 6. definition_cache: false pins bypass mode but still allows runtime override
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_definition_cache_false_allows_runtime_mode_override(tmp_path: Path) -> None:
    disabled_cfg = MCPServerSettings(
        name="nocache",
        url="https://nocache.example.com/mcp",
        definition_cache=False,
    )
    client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("alpha", primitive_tag="sha256:p1")],
                ttl_ms=60_000,
            )
        ]
    )
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"nocache": disabled_cfg},
        clients={"nocache": client},
    )
    state = agg.get_tool_cache_states()[0]
    assert state.mode == "bypass"
    assert state.mode_explicit is True

    updated = await agg.set_tool_cache_mode("optimistic", "nocache")
    assert updated[0].mode == "optimistic"
    assert updated[0].mode_explicit is True


# ---------------------------------------------------------------------------
# 7. Auth partition, AgentCard/CLI, origin label, non-UTF8,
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
                ttl_ms=60_000,
            )
        ]
    )
    agg_anon = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": anon_client},
    )
    assert len(anon_client.list_calls) == 1
    assert agg_anon.get_tool_cache_states()[0].tool_tags == {"public_tool": "sha256:p_pub"}

    # OAuth-active connection (e.g. --oauth or 401 escalation) must NOT hydrate anonymous entry
    oauth_client = _FakePersistentClient(
        list_responses=[
            ListToolsResult(
                tools=[_make_tool("private_tool", primitive_tag="sha256:p_priv")],
                ttl_ms=60_000,
            )
        ]
    )
    agg_oauth = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": server_cfg},
        clients={"demo": oauth_client},
        oauth_active={"demo": True},
    )

    assert len(oauth_client.list_calls) == 1
    assert agg_oauth.get_tool_cache_states()[0].last_event == "attached"
    assert agg_oauth.get_tool_cache_states()[0].tool_tags == {"private_tool": "sha256:p_priv"}

    # Status and clear must use the live OAuth partition, not the configured default.
    assert await agg_oauth.clear_tool_cache("demo") == ["demo"]
    oauth_cache = (await agg_oauth.collect_server_status(initialize=False))["demo"].tool_cache
    anon_cache = (await agg_anon.collect_server_status(initialize=False))["demo"].tool_cache
    assert oauth_cache and oauth_cache.persisted is False
    assert anon_cache and anon_cache.persisted is True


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
        settings=Settings(
            mcp=MCPSettings(
                defaults=MCPDefaultsSettings(definition_cache=False, zero_ttl_policy="turn")
            )
        )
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
            assert registered_cfg.zero_ttl_policy == "turn"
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
                ttl_ms=60_000,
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
async def test_disk_status_and_clear_do_not_create_missing_cache(tmp_path: Path) -> None:
    client = _FakePersistentClient(list_responses=[ListToolsResult(tools=[_make_tool("live")])])
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": MCPServerSettings(name="demo", url="https://example.com/mcp")},
        clients={"demo": client},
    )

    cache = (await agg.collect_server_status(initialize=False))["demo"].tool_cache
    assert cache and cache.persisted is False
    assert await agg.clear_tool_cache("demo") == []
    assert not (tmp_path / "cache" / "mcp-tools").exists()
    assert len(client.list_calls) == 1


@pytest.mark.asyncio
async def test_clear_only_removes_disk_entries_and_keeps_active_catalog(tmp_path: Path) -> None:
    listing = ListToolsResult(tools=[_make_tool("live", primitive_tag="v1")], ttl_ms=60_000)
    clients = {
        "saved": _FakePersistentClient(list_responses=[listing]),
        "memory": _FakePersistentClient(list_responses=[ListToolsResult(tools=[])]),
    }
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={
            name: MCPServerSettings(name=name, url=f"https://example.com/{name}")
            for name in clients
        },
        clients=clients,
    )
    health = agg.cached_server_status()["saved"].tool_cache
    assert health and health.persisted is None
    before = (await agg.collect_server_status(initialize=False))["saved"].tool_cache
    assert before and before.persisted is True
    catalog = await agg.list_tools_with_prepared_tags(refresh=False)
    assert catalog[1]

    assert await agg.clear_tool_cache() == ["saved"]
    assert await agg.clear_tool_cache("saved") == []
    after = (await agg.collect_server_status(initialize=False))["saved"].tool_cache
    assert after and after.persisted is False
    assert not list((tmp_path / "cache" / "mcp-tools").glob("*.json"))
    assert await agg.list_tools_with_prepared_tags(refresh=False) == catalog
    assert all(len(client.list_calls) == 1 for client in clients.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["manual", "automatic", "mode", "subscription"])
async def test_clear_waits_for_inflight_cache_write(tmp_path: Path, trigger: str) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    class SlowRefresh(_FakePersistentClient):
        async def list_tools(self, **kwargs: Any) -> ListToolsResult:
            if self.list_calls:
                started.set()
                await release.wait()
            return await super().list_tools(**kwargs)

    client = SlowRefresh(
        list_responses=[
            ListToolsResult(tools=[]),
            ListToolsResult(tools=[_make_tool("new", primitive_tag="v2")], ttl_ms=60_000),
        ]
    )
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={"demo": MCPServerSettings(name="demo", url="https://example.com/mcp")},
        clients={"demo": client},
    )

    async def refresh() -> None:
        if trigger == "manual":
            assert (await agg.refresh_tool_cache("demo"))[0].ok
        elif trigger == "automatic":
            client.connection_token = object()
            await agg.list_tools()
        elif trigger == "mode":
            await agg.set_tool_cache_mode("bypass", "demo")
            await agg.set_tool_cache_mode("ttl", "demo")
        else:
            await agg.refresh_subscription_state("demo")

    async with asyncio.timeout(5), asyncio.TaskGroup() as tasks:
        tasks.create_task(refresh())
        await started.wait()
        # No entry exists until the blocked fetch commits. Clear must wait for it.
        asyncio.get_running_loop().call_soon(release.set)
        cleared = await agg.clear_tool_cache("demo")

    assert cleared == ["demo"]
    assert not list((tmp_path / "cache" / "mcp-tools").glob("*.json"))
    assert agg.get_tool_cache_states()[0].tool_tags == {"new": "v2"}


@pytest.mark.asyncio
async def test_clear_reports_removed_and_failed_entries_and_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = {
        key: MCPServerSettings(name=key, url=f"https://example.com/{key}")
        for key in ("first", "blocked", "last")
    }
    listing = ListToolsResult(tools=[_make_tool("live", primitive_tag="v1")], ttl_ms=60_000)
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs=configs,
        clients={key: _FakePersistentClient(list_responses=[listing]) for key in configs},
    )
    store = DefinitionCacheStore(tmp_path / "cache" / "mcp-tools")
    blocked = store.lookup_key(configs["blocked"])
    assert blocked and store.has_entry(blocked)
    delete = DefinitionCacheStore.delete

    def selective_delete(self: DefinitionCacheStore, key: str) -> bool:
        if key == blocked:
            raise PermissionError("read-only cache entry")
        return delete(self, key)

    monkeypatch.setattr(DefinitionCacheStore, "delete", selective_delete)
    with pytest.raises(RuntimeError) as exc:
        await agg.clear_tool_cache()
    assert "Failed to clear persisted tool cache for 'blocked': read-only cache entry" in str(
        exc.value
    )
    assert "Cleared: first, last" in str(exc.value)
    assert store.has_entry(blocked)
    assert len(list(store.cache_dir.glob("*.json"))) == 1


@pytest.mark.asyncio
async def test_mode_reports_partial_success_and_keeps_failed_server_in_bypass(
    tmp_path: Path,
) -> None:
    listing = ListToolsResult(tools=[_make_tool("live")])
    clients = {
        "first": _FakePersistentClient(list_responses=[listing]),
        "offline": _FakePersistentClient(list_responses=[listing, RuntimeError("wire down")]),
        "last": _FakePersistentClient(list_responses=[listing]),
    }
    agg = await _attach_aggregator_with_home(
        home_dir=tmp_path,
        server_configs={
            key: MCPServerSettings(name=key, url=f"https://example.com/{key}") for key in clients
        },
        clients=clients,
    )
    await agg.set_tool_cache_mode("bypass")
    with pytest.raises(RuntimeError) as exc:
        await agg.set_tool_cache_mode("optimistic")
    assert "offline" in str(exc.value) and "wire down" in str(exc.value)
    assert "Updated: first, last" in str(exc.value)
    assert {state.server_name: state.mode for state in agg.get_tool_cache_states()} == {
        "first": "optimistic",
        "offline": "bypass",
        "last": "optimistic",
    }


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
                ttl_ms=60_000,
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
    seed_attachment(agg, "demo", server_cfg)
    from fast_agent.mcp.mcp_aggregator import _FetchedServerTools

    agg._persist_server_tools_snapshot(
        "demo",
        _FetchedServerTools(
            tools=[_make_tool("alpha", primitive_tag="sha256:p1")],
            ttl_ms=60_000,
        ),
    )
    assert not cache_dir.exists()
