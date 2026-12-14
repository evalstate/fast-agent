"""Native discovery over a local HTTP origin and through the model/PTC surface."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import aclosing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.config.discovery import (
    DEFAULT_ARD_REGISTRY_URL,
    resolve_effective_discovery_settings,
)
from fast_agent.context import Context
from fast_agent.discovery import (
    AGENT_SKILLS_SCHEMA_URI,
    DISCOVERY_TOOL_NAMES,
    MCP_SERVER_MEDIA_TYPE,
    DiscoverCommandOptions,
    ProbeFinishedEvent,
    ProbeStartedEvent,
    execute_discover_options,
    fetch_document_preview,
    inspect_site,
    inspect_site_stream,
    load_nested_catalog,
    parse_discover_arguments,
    search_ard_registry,
    snapshot_to_json_dict,
)
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.mcp.mcp_aggregator import MCPAttachResult
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.net import (
    FetchedDocument,
    FetchError,
    OutboundNetworkPolicy,
    SafeAsyncHTTPTransport,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

pytestmark = pytest.mark.asyncio
_POLICY = OutboundNetworkPolicy(allow_any_loopback=True)
_SKILL = b"---\nname: weather\ndescription: Weather forecasts\n---\nCheck tomorrow's forecast."
_DIGEST = "sha256:" + hashlib.sha256(_SKILL).hexdigest()
_INDEX: dict[str, Any] = {
    "$schema": AGENT_SKILLS_SCHEMA_URI,
    "skills": [
        {
            "type": "skill-md",
            "name": "weather",
            "description": "Forecasts",
            "url": "/SKILL.md",
            "digest": _DIGEST,
        }
    ],
}
_MANIFEST = {
    "specVersion": "99.1",
    "entries": [
        {
            "type": "application/ai-registry+json",
            "identifier": "urn:air:test:registry",
            "displayName": "Registry",
            "url": "/registry",
        },
        {
            "type": "application/agent-skills+md",
            "identifier": "urn:air:test:weather",
            "displayName": "Weather",
            "url": "/SKILL.md",
        },
    ],
}
_CATALOG = {
    "specVersion": "1.2",
    "entries": [
        {
            "identifier": "urn:air:test:other",
            "type": "text/plain",
            "url": "https://third.example/doc",
            "publisher": "127.0.0.1",
        },
        {
            "identifier": "urn:air:test:catalog",
            "type": "application/ai-catalog+json",
            "url": "/index",
        },
        {
            "identifier": "urn:air:test:inline",
            "type": "application/ai-catalog+json",
            "data": _INDEX,
        },
    ],
}
_LD = {
    "identifier": "urn:air:test:ld",
    "displayName": "Weather notes",
    "type": "text/markdown",
    "url": "/notes",
}
_RESULT = {
    "identifier": "urn:air:test:remote",
    "version": "1",
    "type": "application/mcp-server-card+json",
    "url": "/card",
    "metadata": {"tag": "cloud"},
    "score": 0.98,
}


class _Origin:
    def __init__(self):
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.posts: list[tuple[str, dict[str, Any]]] = []
        self.routes: dict[str, tuple[int, object, dict[str, str]]] = {}

    def serve(
        self,
        path: str,
        body: object,
        *,
        status: int = 200,
        media: str = "application/json",
        **headers: str,
    ):
        self.routes[path] = (status, body, {"Content-Type": media, **headers})


@pytest.fixture
def origin() -> Iterator[tuple[str, _Origin]]:
    state = _Origin()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state.requests.append((self.path, dict(self.headers)))
            status, body, headers = state.routes.get(self.path, (404, b"", {}))
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

        def do_POST(self):
            state.posts.append(
                (self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            )
            self.do_GET()

        def log_message(self, format: str, *args: object):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        base = f"http://127.0.0.1:{server.server_port}"
        state.serve("/", b"<html></html>", media="text/html")
        state.serve("/.well-known/ard.json", _MANIFEST)
        state.serve("/.well-known/ai-catalog.json", _CATALOG)
        state.serve("/.well-known/agent-skills/index.json", _INDEX)
        state.serve("/index", _INDEX)
        state.serve("/SKILL.md", _SKILL, media="text/markdown")
        card = {
            "name": "weather",
            "remotes": [
                {
                    "type": "streamable-http",
                    "url": base + "/endpoint",
                    "headers": [{"name": "X-API-Key", "isSecret": True}],
                }
            ],
        }
        state.serve("/.well-known/mcp/server-card.json", card)
        state.serve(
            "/.well-known/agent-card.json",
            {
                "name": "travel",
                "url": base + "/agent",
                "securitySchemes": {"auth": {"type": "oauth2"}},
            },
        )
        state.serve("/llms.txt", b"# About this site", media="text/plain")
        state.serve("/endpoint", b"", status=405)
        state.serve("/endpoint/server-card", card)
        state.serve(
            "/registry/search",
            {
                "results": [_RESULT],
                "referrals": [
                    {"url": "/custom/find"},
                    {"url": "/broken"},
                    {"url": "/registry/search"},
                ],
                "hasMore": True,
            },
        )
        state.serve(
            "/custom/find",
            {"results": [_RESULT, {**_RESULT, "version": "2"}], "referrals": [{"url": "/too-far"}]},
        )
        state.serve("/broken", b"", status=500)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield base, state
        finally:
            server.shutdown()
            thread.join()


async def test_progressive_storefront(origin, monkeypatch):
    base, state = origin
    monkeypatch.setenv("HF_TOKEN", "should-not-be-sent")
    stream = inspect_site_stream(base, policy=_POLICY)
    for _ in range(7):
        assert isinstance(await anext(stream), ProbeStartedEvent)
        assert not state.requests
    events = [e async for e in stream]
    snapshot = events[-1].snapshot
    assert not snapshot.diagnostics
    assert len(snapshot.probes) == 7 and all(p.status == "ok" for p in snapshot.probes[1:])
    assert all(
        "Authorization" not in headers and "X-HF-Authorization" not in headers
        for _, headers in state.requests
    )
    assert {source.scope for source in snapshot.sources} == {"origin"}
    (skill,) = [item for item in snapshot.resources if item.kind == "skill"]
    assert len(skill.sources) == 2
    assert skill.artifact.digest == _DIGEST and skill.artifact.expected_name == "weather"
    assert skill.digest_state == "present" and skill.first_party
    assert not next(
        item for item in snapshot.resources if item.publisher == "127.0.0.1"
    ).first_party
    assert {r.kind: r.auth_hint for r in snapshot.resources if r.kind in {"mcp", "a2a"}} == {
        "mcp": "key",
        "a2a": "oauth",
    }
    assert await fetch_document_preview(skill, policy=_POLICY) == _SKILL.decode()
    assert snapshot.registries[0].resolved_registry_search_url == base + "/registry/search"
    assert json.loads(json.dumps(snapshot_to_json_dict(snapshot)))["target"] == base


async def test_deep_dual_and_jsonld(origin):
    base, state = origin
    state.serve(
        "/page",
        (
            """<link rel="ard" href="/catalog"><link rel="ai-catalog" href="/ignore">
    <script type="application/ld+json">"""
            + json.dumps([{"@graph": [_LD]}])
            + "</script>"
        ).encode(),
        media="text/html",
        Link='</catalog>; title="catalog, tools"; rel="alternate ai-catalog"',
    )
    state.serve("/catalog", _CATALOG)
    snap = await inspect_site(base + "/page", policy=_POLICY)
    assert snap.parent_site_url == base and not snap.diagnostics
    assert {source.scope for source in snap.sources} == {"page"}
    assert [path for path, _ in state.requests] == ["/page", "/catalog"]
    assert any(item.name == "Weather notes" for item in snap.resources)
    other = next(item for item in snap.resources if item.name == "other")
    assert [src.kind for src in other.sources] == ["ai_catalog", "ard_manifest"]


async def test_probe_failures_and_direct_endpoint(origin):
    base, state = origin
    state.serve("/.well-known/ard.json", b"", status=500)
    state.serve("/.well-known/ai-catalog.json", {"specVersion": "2.0", "entries": []})
    state.serve("/.well-known/agent-skills/index.json", b"", status=410)
    state.serve("/.well-known/agent-card.json", b"", status=302, Location="http://169.254.169.254/")
    state.serve("/.well-known/mcp/server-card.json", b"{")
    state.routes.pop("/llms.txt")
    snapshot = await inspect_site(base, policy=_POLICY)
    assert len(snapshot.diagnostics) == 4
    assert any("HTTP 500" in d.message for d in snapshot.diagnostics)
    assert any(d.code == "unsupported_spec_version" for d in snapshot.diagnostics)
    assert sum(p.status == "not_found" for p in snapshot.probes) == 2
    assert sum(p.status == "blocked" for p in snapshot.probes) == 1
    state.requests.clear()
    direct = await inspect_site(base + "/registry/search", policy=_POLICY)
    assert not state.requests and direct.registries[0].artifact.is_search_endpoint
    fallback = await inspect_site(base + "/endpoint", policy=_POLICY)
    assert fallback.resources[0].kind == "mcp"
    assert state.requests[-1][1]["Accept"] == MCP_SERVER_MEDIA_TYPE


async def test_nested_catalog_checks(origin):
    base, _ = origin
    site = await inspect_site(base + "/.well-known/ai-catalog.json", policy=_POLICY)
    remote, inline = [r for r in site.resources if r.kind == "catalog"]
    for entry in (remote, inline):
        nested = await load_nested_catalog(entry, policy=_POLICY)
        assert nested.resources[0].artifact.expected_name == "weather"
    with pytest.raises(ValueError, match="cycle"):
        await load_nested_catalog(remote, policy=_POLICY, visited_urls=frozenset({base + "/index"}))
    with pytest.raises(ValueError, match="depth"):
        await load_nested_catalog(remote, policy=_POLICY, depth=5)
    for item in (inline, remote):
        with pytest.raises(ValueError, match="inline|mismatch"):
            await load_nested_catalog(
                replace(item, artifact=replace(item.artifact, digest=_DIGEST)), policy=_POLICY
            )


async def test_configured_provider_fallback(monkeypatch):
    async def no_publication(url, **kwargs):
        if ".well-known" in url or "llms.txt" in url:
            raise FetchError("Missing", status_code=404)
        return FetchedDocument(url, url, 200, "text/html", {}, b"<html></html>")

    monkeypatch.setattr("fast_agent.discovery.site.fetch_document", no_publication)
    result = await inspect_site(
        "huggingface.co",
        policy=OutboundNetworkPolicy(),
        effective_settings=resolve_effective_discovery_settings(Settings()),
        kinds=("skill",),
    )
    assert not result.resources
    assert result.registries[0].sources[0].configured_not_advertised
    assert result.registries[0].resolved_registry_search_url == DEFAULT_ARD_REGISTRY_URL


@pytest.mark.parametrize("count", [1, 2, 3])
async def test_numbered_registry_page_skips_first_page(origin, count):
    base, state = origin
    results = [{**_RESULT, "version": str(i)} for i in range(1, count + 1)]
    state.serve("/numbered/search", {"results": results})

    page = await search_ard_registry(
        base + "/numbered", query="weather", policy=_POLICY, page=2, limit=2
    )

    assert state.posts[-1][1]["pageSize"] == 4
    assert [item.version for item in page.registry_results] == (["3"] if count == 3 else [])
    assert not page.has_more


async def test_registry_query_and_explicit_combined_mode(origin):
    base, state = origin
    result = await search_ard_registry(
        base + "/registry",
        query="weather",
        policy=_POLICY,
        follow_referrals=True,
        federation="none",
        kinds=("mcp",),
        contexts=(("x", "https://example.org"),),
        limit=10,
    )
    assert result.has_more and len(result.registries) == 3
    assert {item.version for item in result.registry_results} == {"1", "2"}
    assert (
        result.registry_results[0].metadata == {"tag": "cloud"}
        and result.registry_results[0].score == 0.98
    )
    assert result.registry_results[1].fetch_origin == base + "/custom/find"
    assert result.registries[0].resolved_registry_search_url == base + "/custom/find"
    assert all(r.is_referral and r.artifact.is_search_endpoint for r in result.registries)
    assert [d.code for d in result.diagnostics] == ["referral_failed"]
    assert len(state.posts) == 3
    _, payload = state.posts[0]
    assert (
        payload["query"]["text"] == "weather"
        and MCP_SERVER_MEDIA_TYPE in payload["query"]["filter"]["type"]
    )
    assert payload["query"]["@context"] == {"x": "https://example.org"}
    assert payload["federation"] == "referrals" and payload["pageSize"] == 10
    assert "limit" not in payload and "offset" not in payload
    assert all(body["federation"] == "none" for _, body in state.posts[1:])
    settings = Settings()
    settings.discovery.allow_local = True
    combined = await execute_discover_options(
        DiscoverCommandOptions(url=base, query="WeAThEr"),
        effective_settings=resolve_effective_discovery_settings(settings),
    )
    assert combined.registry_results[0].version == "1"
    assert {r.kind for r in combined.resources} == {"skill", "mcp"}


async def test_tool_toggle_and_sandbox(origin, tmp_path: Path, monkeypatch):
    pytest.importorskip("pydantic_monty")
    base, state = origin
    settings = Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))
    settings.discovery.allow_local = True
    settings.skills.directories = [str(tmp_path / "skills")]
    agent = McpAgent(
        config=AgentConfig(name="native-discovery", servers=[], shell=False, cwd=tmp_path),
        context=Context(config=settings),
    )

    async def attach(*, server_name: str, server_config: Any):
        assert server_config.url == base + "/endpoint" and server_config.preserve_url_path
        return MCPAttachResult(server_name, "http", True, False, ["weather__forecast"], [], [])

    monkeypatch.setattr(agent, "attach_mcp_server", attach)
    try:
        await agent.attach_llm(ModelFactory.create_factory("passthrough"))
        assert (await agent.tool_surface()).find("discover_search") is None
        await agent.generate("baseline")
        agent.set_discovery_tools_enabled(True)
        surface = await agent.tool_surface()
        assert all((item := surface.find(name)) and item.late for name in DISCOVERY_TOOL_NAMES)
        code = f"""
s = await discover_search(url="{base}", query="weather")
print(s["mode"], [i["name"] for i in s["results"]])
a = [i["next"]["args"] for i in s["results"] if i["kind"]=="skill"][0]
print(a["expected_name"],a["digest"],a["media_type"])
k = await discover_fetch_skill(**a,install=True)
c = await discover_connect_mcp(card_url="{base}/endpoint/server-card")
print(k["name"], c["status"], c["tools"])
"""
        result = await agent.call_tool("exec_sandbox", {"code": code})
        text = "".join(b.text for b in result.content if isinstance(b, TextContent))
        assert not result.is_error, text
        assert "weather attached ['weather__forecast']" in text and _DIGEST in text, text
        assert (tmp_path / "skills/weather/SKILL.md").read_bytes() == _SKILL
        assert len(state.posts) == 1
        agent.set_discovery_tools_enabled(False)
        off = await agent.tool_surface()
        assert all(off.find(name) is None for name in DISCOVERY_TOOL_NAMES)
        retired = await agent.call_tool(
            "exec_sandbox", {"code": 'await discover_search(query="retired")'}
        )
        assert retired.is_error
        assert "no longer available" in "".join(
            b.text for b in retired.content if isinstance(b, TextContent)
        )
        agent.restore_ptc(False)
        agent.set_discovery_tools_enabled(True)
        assert set(DISCOVERY_TOOL_NAMES) <= {tool.name for tool in (await agent.list_tools()).tools}
    finally:
        await agent.shutdown()


async def test_model_does_not_automatically_query_third_party(origin):
    base, state = origin
    state.serve(
        "/page",
        {
            "specVersion": "0.9",
            "entries": [
                {"type": "application/ai-registry+json", "url": "https://third.example/registry"}
            ],
        },
    )
    settings = Settings()
    settings.discovery.allow_local = True
    settings.discovery.tools_enabled = True
    agent = McpAgent(
        config=AgentConfig(name="native-discovery", servers=[], shell=False),
        context=Context(config=settings),
    )
    try:
        result = await agent.call_tool(
            "discover_search", {"url": base + "/page", "query": "weather"}
        )
        text = "".join(b.text for b in result.content if isinstance(b, TextContent))
        assert not result.is_error, text
        data = json.loads(text)
        assert not data["warnings"] and not state.posts
        assert data["referrals"][0]["next"]["args"] == {
            "registry": "https://third.example/registry/search",
            "query": "weather",
        }
    finally:
        await agent.shutdown()


async def test_digest_verification_and_conflicts(origin):
    base, state = origin
    doc = b"# What we do"
    digest = "sha512:" + hashlib.sha512(doc).hexdigest()
    state.serve("/llms.txt", doc, media="text/plain")
    state.serve(
        "/.well-known/ard.json",
        {
            "entries": [
                {**_LD, "url": "/llms.txt", "digest": digest, "type": "text/llms.txt"},
                {**_LD, "digest": "md5:not-valid", "identifier": "urn:air:test:unsafe"},
            ]
        },
    )
    state.serve(
        "/.well-known/ai-catalog.json",
        {
            "specVersion": "0.2",
            "entries": [
                {"type": "text/plain", "url": "/llms.txt#extra", "digest": _DIGEST},
                {
                    "type": "application/mcp-server-card+json",
                    "data": {"url": base + "/mcp"},
                    "digest": _DIGEST,
                },
            ],
        },
    )
    snapshot = await inspect_site(base, policy=_POLICY)
    about = next(r for r in snapshot.resources if r.artifact.url == base + "/llms.txt")
    assert about.digest_state == "verified" and about.artifact.digest == digest
    assert "conflicting_digests" in {d.code for d in about.diagnostics}
    invalid = [r for r in snapshot.resources if r.digest_state == "invalid"]
    assert len(invalid) == 2 and not any(r.is_actionable for r in invalid)


async def test_dual_advertisement_after_redirect(origin):
    base, state = origin
    state.serve(
        "/page",
        b"<html></html>",
        media="text/html",
        Link='</one>; rel=ard, </two>; rel="ai-catalog"',
    )
    for path in ["/one", "/two"]:
        state.serve(path, b"", status=302, Location="/catalog")
    state.serve("/catalog", _CATALOG)
    result = await inspect_site(base + "/page", policy=_POLICY)
    assert not result.diagnostics
    assert all(
        [s.kind for s in item.sources] == ["ai_catalog", "ard_manifest"]
        for item in result.resources
    )
    assert len(result.resources) == 3


async def test_direct_resources_and_strict_entries(origin):
    base, state = origin
    state.serve("/guide", _SKILL, media="text/markdown")
    state.serve(
        "/other", {"name": "agent", "supportedInterfaces": [{"url": "https://other.example/agent"}]}
    )
    state.serve("/api", {"openapi": "3.0.1", "info": {"title": "Weather API"}})
    state.serve(
        "/descriptor",
        {"name": "weather", "url": "/SKILL.md"},
        media="application/agent-skills+json",
    )
    state.serve(
        "/manifest",
        {
            "specVersion": "unrelated",
            "entries": [
                _LD,
                {**_LD, "identifier": "not-an-air-urn"},
                {**_LD, "data": None},
                {**_LD, "displayName": ""},
            ],
        },
        media="application/ard+json",
    )
    for path, kind in [
        ("/guide", "skill"),
        ("/other", "a2a"),
        ("/api", "doc"),
        ("/descriptor", "skill"),
    ]:
        result = await inspect_site(base + path, policy=_POLICY)
        assert not result.diagnostics
        assert result.resources[0].kind == kind
        if path == "/other":
            assert not result.resources[0].first_party
    manifest = await inspect_site(base + "/manifest", policy=_POLICY)
    assert len(manifest.resources) == 1 and len(manifest.diagnostics) == 3
    state.serve("/bad-index", {**_INDEX, "$schema": "https://example.org/unsupported"})
    assert (await inspect_site(base + "/bad-index", policy=_POLICY)).diagnostics
    state.serve("/bad-index", {**_INDEX, "skills": [{**_INDEX["skills"][0], "digest": "md5:no"}]})
    invalid = await inspect_site(base + "/bad-index", policy=_POLICY)
    assert not invalid.resources and invalid.diagnostics


async def test_early_stream_exit_cancels_probes_and_closes_shared_transport(monkeypatch):
    active = set()
    closed = []
    original = SafeAsyncHTTPTransport.aclose

    async def close(transport):
        assert not active
        closed.append(transport)
        await original(transport)

    async def fetch(url, **kwargs):
        active.add(url)
        try:
            if url.endswith("site.test"):
                await asyncio.sleep(0)
                return FetchedDocument(url, url, 200, "text/html", {}, b"<html></html>")
            await asyncio.Event().wait()
        finally:
            active.remove(url)

    monkeypatch.setattr(SafeAsyncHTTPTransport, "aclose", close)
    monkeypatch.setattr("fast_agent.discovery.site.fetch_document", fetch)
    async with aclosing(inspect_site_stream("https://site.test", policy=_POLICY)) as stream:
        async for event in stream:
            if isinstance(event, ProbeFinishedEvent):
                assert active
                break
    assert not active and len(closed) == 1


async def test_explicit_query_and_domain_never_disclose_to_other_port(origin):
    base, state = origin
    state.serve(
        "/page",
        {
            "specVersion": "1.0",
            "entries": [{"type": "application/ai-registry+json", "url": "http://127.0.0.1:1"}],
        },
    )
    opts = parse_discover_arguments(f"{base}/page --query weather")
    assert opts.url == base + "/page" and opts.query == "weather"
    settings = Settings()
    settings.discovery.allow_local = True
    result = await execute_discover_options(
        opts, effective_settings=resolve_effective_discovery_settings(settings)
    )
    assert not result.registries[0].first_party
    assert not result.diagnostics and not state.posts


async def test_discovery_tool_enablement_is_clone_local(tmp_path):
    agent = McpAgent(
        config=AgentConfig(name="clone-discovery", servers=[], shell=False, cwd=tmp_path),
        context=Context(config=Settings(), server_registry=ServerRegistry()),
    )
    try:
        await agent.initialize()
        await agent.attach_llm(ModelFactory.create_factory("passthrough"))
        agent.set_discovery_tools_enabled(True)
        clone = await agent.spawn_isolated_instance()
        try:
            assert isinstance(clone, McpAgent)
            assert (await clone.tool_surface()).find("discover_search")
            clone.set_discovery_tools_enabled(False)
            assert not (await clone.tool_surface()).find("discover_search")
            assert (await agent.tool_surface()).find("discover_search")
        finally:
            await clone.shutdown()
    finally:
        await agent.shutdown()


async def test_combined_model_results_merge_featured_skill_before_limit(origin):
    base, state = origin
    state.serve("/registry/search", {"results": [_MANIFEST["entries"][1], _RESULT]})
    settings = Settings()
    settings.discovery.allow_local = True
    settings.discovery.tools_enabled = True
    agent = McpAgent(
        config=AgentConfig(name="combined-search", servers=[], shell=False),
        context=Context(config=settings),
    )
    try:
        result = await agent.call_tool(
            "discover_search", {"url": base, "query": "weather", "limit": 3}
        )
        text = "".join(b.text for b in result.content if isinstance(b, TextContent))
        assert not result.is_error, text
        items = json.loads(text)["results"]
        skills = [item for item in items if item["kind"] == "skill"]
        assert len(skills) == 1
        assert skills[0]["next"]["args"]["digest"] == _DIGEST
        assert any(item["url"] == base + "/card" for item in items)
    finally:
        await agent.shutdown()


async def test_multi_remote_search_connects_only_the_selected_group(origin, monkeypatch):
    base, state = origin
    card_path = "/.well-known/mcp/server-card.json"
    card = {
        "name": "weather",
        "remotes": [
            {"type": "sse", "url": base + "/events"},
            {"type": "streamable-http", "url": "https://other.example/mcp"},
        ],
    }
    state.serve(card_path, b"", status=302, Location="/current-card")
    state.serve("/current-card", card)
    digest = "sha256:" + hashlib.sha256(json.dumps(card).encode()).hexdigest()
    state.serve(
        "/.well-known/ai-catalog.json",
        {"specVersion": "1.0", "entries": [{**_RESULT, "url": card_path, "digest": digest}]},
    )
    settings = Settings()
    settings.discovery.allow_local = True
    settings.discovery.tools_enabled = True
    agent = McpAgent(
        config=AgentConfig(name="select-remote", servers=[], shell=False),
        context=Context(config=settings),
    )
    connections = []

    async def attach(*, server_name: str, server_config: Any):
        connections.append((server_config.transport, server_config.url))
        return MCPAttachResult(server_name, "sse", True, False, [], [], [])

    monkeypatch.setattr(agent, "attach_mcp_server", attach)
    try:
        result = await agent.call_tool("discover_search", {"url": base, "kind": "mcp"})
        items = json.loads("".join(b.text for b in result.content if isinstance(b, TextContent)))
        primary = next(row for row in items["results"] if row["url"] == base + card_path)
        assert primary["first_party"]
        action = primary["next"]
        assert action["args"]["digest"] == digest
        connected = await agent.call_tool(action["tool"], action["args"])
        assert not connected.is_error, connected.content
        assert connections == [("sse", base + "/events")]
    finally:
        await agent.shutdown()


async def test_invalid_parent_digest_blocks_expanded_index_and_card(origin):
    base, state = origin
    card_path = "/.well-known/mcp/server-card.json"
    index_path = "/.well-known/agent-skills/index.json"
    state.serve("/.well-known/ard.json", {"entries": []})
    state.serve(
        card_path,
        {
            "name": "weather",
            "remotes": [
                {"type": "sse", "url": base + "/events"},
                {"type": "streamable-http", "url": "https://other.example/mcp"},
            ],
        },
    )
    state.serve(
        "/.well-known/ai-catalog.json",
        {
            "specVersion": "1.0",
            "entries": [
                {**_RESULT, "url": card_path, "digest": _DIGEST},
                {"type": "application/agent-skills+json", "url": index_path, "digest": _DIGEST},
            ],
        },
    )
    snapshot = await inspect_site(base, policy=_POLICY)
    assert {d.url for d in snapshot.diagnostics if d.code == "digest_mismatch"} == {
        base + card_path,
        base + index_path,
    }
    assert not any(r.is_actionable for r in snapshot.resources if r.kind in {"mcp", "skill"})


async def test_page_catalog_removes_only_fallback_expansions(origin):
    base, state = origin
    state.serve("/", b"<html></html>", media="text/html", Link='</preferred>; rel="ai-catalog"')
    shared = {**_RESULT, "identifier": "urn:air:test:shared", "url": "/shared"}
    well_known = "/.well-known/mcp/server-card.json"
    state.serve(
        "/.well-known/ai-catalog.json",
        {
            "specVersion": "1.0",
            "entries": [
                _RESULT,
                shared,
                {**_RESULT, "identifier": "urn:air:test:known", "url": well_known},
            ],
        },
    )
    # Mentioning the same URL as a document does not advertise an MCP card.
    state.serve("/preferred", {"specVersion": "1.0", "entries": [shared, {**_LD, "url": "/card"}]})
    state.serve("/card", {"name": "fallback", "url": base + "/fallback"})
    state.serve("/shared", {"name": "shared", "url": base + "/shared-endpoint"})

    snapshot = await inspect_site(base, policy=_POLICY)

    assert any(probe.url == base + "/card" and probe.status == "ok" for probe in snapshot.probes)
    assert not any(src.document_url == base + "/card" for src in snapshot.sources)
    assert {
        r.artifact.url: r.artifact.remote_urls
        for r in snapshot.resources
        if r.kind == "mcp" and r.is_actionable
    } == {base + well_known: (base + "/endpoint",), base + "/shared": (base + "/shared-endpoint",)}


async def test_bad_catalog_pin_removes_its_linked_card(origin):
    base, state = origin
    state.serve(
        "/.well-known/ard.json",
        {
            "entries": [
                {
                    **_LD,
                    "type": "application/ai-catalog+json",
                    "url": "/.well-known/ai-catalog.json",
                    "digest": _DIGEST,
                }
            ]
        },
    )
    state.serve("/.well-known/ai-catalog.json", {"specVersion": "1.0", "entries": [_RESULT]})
    state.serve("/card", {"name": "extra", "url": base + "/extra"})
    snapshot = await inspect_site(base, policy=_POLICY)
    assert any(d.code == "digest_mismatch" for d in snapshot.diagnostics)
    assert not any(r.artifact.url == base + "/card" for r in snapshot.resources)


async def test_mutually_advertised_catalogs_finish_without_repeating_probes(origin):
    base, state = origin
    ard = "/.well-known/ard.json"
    catalog = "/.well-known/ai-catalog.json"
    for path, target in ((ard, catalog), (catalog, ard)):
        state.serve(
            path,
            {
                "specVersion": "1.0",
                "entries": [{**_LD, "type": "application/agent-skills+json", "url": target}],
            },
        )

    events = []
    async with aclosing(inspect_site_stream(base, policy=_POLICY)) as stream:
        async for event in stream:
            events.append(event)
            assert len(events) < 30, "cached catalogs keep scheduling each other"
    assert all(probe.status != "running" for probe in events[-1].snapshot.probes)
    paths = [path for path, _ in state.requests]
    assert paths.count(ard) == paths.count(catalog) == 1


async def test_multi_remote_server_card_and_expanded_index_suppression(origin):
    from fast_agent.commands.renderers.discover_markdown import party_words, resource_host
    from fast_agent.discovery.service import inspect_site
    from fast_agent.mcp.server_card import resolve_mcp_server_card

    base, state = origin
    # Advertise /.well-known/agent-skills/index.json inside both ARD and AI Catalog
    # (Cloudflare pattern), plus a multi-remote Server Card with optional/OAuth headers.
    state.serve(
        "/.well-known/ard.json",
        {
            "specVersion": "1.0",
            "entries": [
                {
                    "identifier": "urn:air:example.com:docs:skills",
                    "displayName": "Agent Skills JSON Index",
                    "type": "application/json",
                    "url": base + "/.well-known/agent-skills/index.json",
                }
            ],
        },
    )
    state.serve(
        "/.well-known/ai-catalog.json",
        {
            "specVersion": "1.0",
            "entries": [
                {
                    "identifier": "urn:air:example.com:skills:index",
                    "displayName": "Skills Index",
                    "type": "application/agent-skills+json",
                    "url": base + "/.well-known/agent-skills/index.json",
                },
                {
                    "identifier": "urn:air:example.com:mcp:server-card",
                    "displayName": "Cloud MCP Suite",
                    "type": "application/mcp-server-card+json",
                    "url": base + "/.well-known/mcp/server-card.json",
                    "description": "Catalog pointer description.",
                },
            ],
        },
    )
    state.serve(
        "/.well-known/mcp/server-card.json",
        {
            "$schema": "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json",
            "name": "com.example/mcp",
            "title": "Cloud MCP Suite",
            "description": "Full MCP suite description.",
            "remotes": [
                {
                    "url": "https://mcp.example.net/mcp",
                    "type": "streamable-http",
                    "headers": [
                        {
                            "name": "Authorization",
                            "description": "Bearer token. Required if not using OAuth.",
                            "isRequired": False,
                            "isSecret": True,
                        }
                    ],
                },
                {
                    "url": "https://docs.mcp.example.net/mcp",
                    "type": "streamable-http",
                },
                {
                    "url": "https://ops.mcp.example.net/mcp",
                    "type": "streamable-http",
                    "headers": [
                        {
                            "name": "Authorization",
                            "description": "Optional key if not using OAuth.",
                            "is_required": False,
                            "is_secret": True,
                        }
                    ],
                },
            ],
        },
    )

    snap = await inspect_site(base, policy=_POLICY)
    # Expanded index.json container must not appear as a fake skill or doc row.
    assert [r.name for r in snap.resources if r.kind == "skill"] == ["weather"]
    assert all(
        "index.json" not in (r.artifact.url or "") for r in snap.resources
    )

    mcps = [r for r in snap.resources if r.kind == "mcp"]
    assert [r.name for r in mcps] == [
        "Cloud MCP Suite",
        "docs.mcp.example.net",
        "ops.mcp.example.net",
    ]
    assert [r.auth_hint for r in mcps] == ["oauth", "none", "oauth"]
    assert resource_host(mcps[0]) == "mcp.example.net"
    assert party_words(mcps[0]) == "third-party: mcp.example.net"
    assert mcps[0].description == "Full MCP suite description."
    # Distinct server names prevent collisions when connecting multiple remotes.
    assert mcps[1].artifact.inline_data is not None
    assert mcps[2].artifact.inline_data is not None
    resolved_docs = resolve_mcp_server_card(mcps[1].artifact.inline_data, policy=_POLICY)
    resolved_ops = resolve_mcp_server_card(mcps[2].artifact.inline_data, policy=_POLICY)
    assert resolved_docs.server_name != resolved_ops.server_name
    assert resolved_docs.endpoint_url == "https://docs.mcp.example.net/mcp"


async def test_ard_page_token_and_opportunistic_well_known_html_and_401(origin):
    base, state = origin
    state.serve(
        "/strict/search",
        {
            "results": [_RESULT],
            "pageToken": "cursor-next-2",
        },
    )
    page1 = await search_ard_registry(base + "/strict", query="flux", policy=_POLICY, limit=5)
    assert page1.has_more is True
    assert page1.next_page_token == "cursor-next-2"
    _, body1 = state.posts[-1]
    assert set(body1.keys()) == {"query", "pageSize", "federation"}

    state.serve("/strict/search", {"results": [{**_RESULT, "version": "2"}]})
    page2 = await search_ard_registry(
        base + "/strict", query="flux", policy=_POLICY, page=2, limit=5, page_token="cursor-next-2"
    )
    assert [item.version for item in page2.registry_results] == ["2"]
    assert not page2.has_more
    _, body2 = state.posts[-1]
    assert body2["pageToken"] == "cursor-next-2"
    assert "limit" not in body2 and "offset" not in body2

    # Opportunistic 401/403 and SPA HTML catch-all on unlinked well-known paths become not_found.
    state.serve("/.well-known/agent-card.json", b"Unauthorized", status=401)
    state.serve("/llms.txt", b"<!doctype html><html><body>SPA</body></html>", media="text/html")
    snap = await inspect_site(base, policy=_POLICY)
    assert not snap.diagnostics
    by_url = {p.url: p.status for p in snap.probes}
    assert by_url[base + "/.well-known/agent-card.json"] == "not_found"
    assert by_url[base + "/llms.txt"] == "not_found"
