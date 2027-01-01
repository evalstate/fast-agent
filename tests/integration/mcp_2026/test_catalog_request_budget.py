"""Count JSON-RPC requests after both fast-agent and SDK caching.

The HTTP peer has no app resources or subscriptions. A passthrough
tool turn makes two model requests (call, then answer) and executes one tool.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from functools import partial
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Literal

import httpx2
import pytest
from mcp_types import LATEST_PROTOCOL_VERSION, CallToolRequest, CallToolRequestParams

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.commands.harness import execute_harness_command
from fast_agent.config import MCPServerSettings, MCPSettings, Settings
from fast_agent.config.shell import ProgrammaticToolCallingSettings
from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.llm.internal.playback import PlaybackLLM
from fast_agent.mcp.mcp_connection_manager import MCPConnectionManager
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp_server_registry import ServerRegistry
from fast_agent.tools.tool_surface import ToolContextCounts
from fast_agent.types import RequestParams
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.mcp.server_declaration import ZeroTtlPolicy
    from fast_agent.types import PromptMessageExtended
    from fast_agent.ui.live.picker_sheets import McpServerSheet

pytestmark = [pytest.mark.integration, pytest.mark.asyncio]

PING = "***CALL_TOOL demo__ping {}"
PRIMITIVE_TAG = "io.modelcontextprotocol/primitiveTag"


class CatalogPeer:
    """Respond to serialized requests, without mocking the agent, aggregator or SDK."""

    def __init__(self, home: Path) -> None:
        self.home = home
        self.ttl_ms: int | None = 60_000
        self.tag: str | None = None
        self.tool_name = "ping"
        self.capabilities: dict[str, Any] = {"tools": {}, "resources": {}}
        self.tools: list[dict[str, Any]] | None = None
        self.stale_behavior: Literal["accepted", "rejected", "ignore"] = "accepted"
        self.fail_next_list = False
        self.stale_input_round = False
        self.output_schema: dict[str, Any] | None = None
        self.structured_content: dict[str, Any] | None = None
        self.methods: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.call_headers: list[httpx2.Headers] = []

    @property
    def call_tags(self) -> list[str | None]:
        return [p.get("_meta", {}).get(PRIMITIVE_TAG) for p in self.calls]

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        payload = json.loads(request.content)
        method = payload["method"]
        self.methods.append(method)
        meta = payload.get("params", {}).get("_meta", {})
        assert "io.modelcontextprotocol/knownTags" not in meta
        if method != "tools/call":
            assert PRIMITIVE_TAG not in meta
            assert "Mcp-Primitive-Tag" not in request.headers
        if method == "notifications/initialized":
            return httpx2.Response(202)

        envelope = {"jsonrpc": "2.0", "id": payload["id"]}
        capabilities = self.capabilities
        result: dict[str, Any] = {}
        if self.ttl_ms is not None:
            result["resultType"] = "complete"
            if method != "tools/call":
                result.update(ttlMs=self.ttl_ms, cacheScope="private")

        match method:
            case "initialize":
                result.update(
                    protocolVersion="2025-11-25",
                    serverInfo={"name": "catalog", "version": "1"},
                    capabilities=capabilities,
                )
            case "server/discover":
                result.update(
                    supportedVersions=[LATEST_PROTOCOL_VERSION], capabilities=capabilities
                )
            case "prompts/list":
                result["prompts"] = []
            case "resources/list":
                result["resources"] = []
            case "tools/list":
                if self.fail_next_list:
                    self.fail_next_list = False
                    error = {"code": -32603, "message": "Catalog temporarily unavailable"}
                    return httpx2.Response(200, json={**envelope, "error": error})
                if self.tools is not None:
                    result["tools"] = [dict(t) for t in self.tools]
                else:
                    tool: dict[str, Any] = {
                        "name": self.tool_name,
                        "inputSchema": {
                            "type": "object",
                            "properties": {"q": {"type": "string", "x-mcp-header": "Query"}},
                        },
                    }
                    if self.output_schema:
                        tool["outputSchema"] = self.output_schema
                    if self.tag:
                        # Prototype substitute for the proposed top-level Tool.tag.
                        tool["_meta"] = {PRIMITIVE_TAG: self.tag}
                    result["tools"] = [tool]
            case "tools/call":
                params = payload["params"]
                if self.tools is not None:
                    tool_by_name = {t["name"]: t for t in self.tools}
                    assert params["name"] in tool_by_name
                    expected_tag = tool_by_name[params["name"]].get("_meta", {}).get(PRIMITIVE_TAG)
                else:
                    assert params["name"] == self.tool_name
                    expected_tag = self.tag
                self.calls.append(params)
                self.call_headers.append(request.headers)
                tag = meta.get(PRIMITIVE_TAG)
                assert request.headers.get_list("Mcp-Primitive-Tag") == ([tag] if tag else [])
                if self.stale_input_round and "requestState" not in params:
                    result = {
                        "resultType": "input_required",
                        "requestState": "resume",
                        "_meta": {"io.modelcontextprotocol/stale": True},
                    }
                    return httpx2.Response(200, json={**envelope, "result": result})
                if tag != expected_tag and self.stale_behavior != "ignore":
                    if self.stale_behavior == "rejected":
                        error = {"code": -32030, "message": "Definition tag mismatch"}
                        return httpx2.Response(409, json={**envelope, "error": error})
                    result["_meta"] = {"io.modelcontextprotocol/stale": True}
                result["content"] = [{"type": "text", "text": "pong"}]
                if self.structured_content is not None:
                    result["structuredContent"] = self.structured_content
            case _:
                pytest.fail(f"Unexpected MCP request: {method}")

        return httpx2.Response(200, json={**envelope, "result": result})

    def agent(
        self,
        *,
        bypass: bool = False,
        ptc: bool = False,
        ptc_search_forced: bool = False,
        direct_tools: list[str] | None = None,
        zero_ttl_policy: ZeroTtlPolicy | None = None,
    ) -> McpAgent:
        server = MCPServerSettings(
            transport="http",
            url="https://catalog.invalid/mcp",
            protocol_mode="legacy" if self.ttl_ms is None else "modern",
            definition_cache=not bypass,
        )
        if zero_ttl_policy is not None:
            server.zero_ttl_policy = zero_ttl_policy
        settings = Settings(
            home=str(self.home),
            mcp=MCPSettings(servers={"demo": server}),
            ptc=ProgrammaticToolCallingSettings(enabled=ptc, direct_tools=direct_tools or []),
        )
        context = Context(config=settings, server_registry=ServerRegistry(config=settings))
        context.ptc_search_forced = ptc_search_forced
        agent = McpAgent(AgentConfig("probe", servers=["demo"]), context=context)
        agent._llm = PassthroughLLM()
        return agent


@pytest.fixture
def peer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> CatalogPeer:
    peer = CatalogPeer(tmp_path)
    client = partial(httpx2.AsyncClient, transport=httpx2.MockTransport(peer))
    monkeypatch.setattr(httpx2, "AsyncClient", client)
    return peer


@pytest.mark.parametrize(
    ("ttl_ms", "bypass", "tool_lists", "resource_lists"),
    [
        pytest.param(None, False, 1, 1, id="legacy-connection"),
        pytest.param(60_000, False, 1, 1, id="within-ttl"),
        pytest.param(0, False, 1, 1, id="zero-ttl"),
        pytest.param(60_000, True, 5, 5, id="bypass"),
    ],
)
async def test_two_tool_turns(
    peer: CatalogPeer, ttl_ms: int | None, bypass: bool, tool_lists: int, resource_lists: int
) -> None:
    peer.ttl_ms = ttl_ms
    negotiation = (
        {"initialize": 1, "notifications/initialized": 1}
        if ttl_ms is None
        else {"server/discover": 1}
    )
    async with peer.agent(bypass=bypass) as agent:
        assert Counter(peer.methods) == {**negotiation, "tools/list": 1, "resources/list": 1}
        for _ in range(2):
            assert await agent.send(PING) == "pong"
        before = peer.methods.copy()
        assert "demo" in await execute_harness_command(agent, "/mcp cache")
        assert peer.methods == before
    assert Counter(peer.methods) == {
        **negotiation,
        "tools/list": tool_lists,
        "resources/list": resource_lists,
        "tools/call": 2,
    }


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
@pytest.mark.parametrize(
    ("ttl_ms", "policy"), [(None, None), (0, None), (60_000, None), (0, "step")]
)
async def test_nested_ptc_calls_do_not_relist(
    peer: CatalogPeer, ttl_ms: int | None, policy: ZeroTtlPolicy | None
) -> None:
    peer.ttl_ms = ttl_ms
    async with peer.agent(ptc=True, zero_ttl_policy=policy) as agent:
        peer.methods.clear()
        code = "print(await demo__ping())\nprint(await demo__ping())"
        answer = await agent.send("***CALL_TOOL exec_sandbox " + json.dumps({"code": code}))
        assert answer.count("pong") == 2
        if policy == "step":
            assert peer.methods == [
                "tools/list",
                "resources/list",
                "tools/call",
                "tools/call",
                "tools/list",
            ]
        else:
            assert peer.methods == ["tools/call", "tools/call"]


@pytest.mark.parametrize(
    "ptc",
    [
        False,
        pytest.param(
            True, marks=pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
        ),
    ],
    ids=["direct", "ptc"],
)
@pytest.mark.parametrize("pin", [None, "v1"], ids=["untagged", "tagged"])
async def test_refresh_during_generation_keeps_advertised_tag(
    peer: CatalogPeer, ptc: bool, pin: str | None
) -> None:
    peer.tag = pin
    peer.stale_behavior = "ignore"  # The server still honors the original call.

    class RefreshingModel(PassthroughLLM):
        async def generate(self, *args: Any, **kwargs: Any) -> PromptMessageExtended:
            reply = await super().generate(*args, **kwargs)
            if reply.tool_calls:
                # The call is already authored, but has not reached the tool runner.
                peer.tag = "v2"
                await execute_harness_command(agent, "/tools cache refresh demo")
            return reply

    async with peer.agent(ptc=ptc) as agent:
        peer.methods.clear()
        agent._llm = RefreshingModel()
        command = (
            """***CALL_TOOL exec_sandbox {"code":"await demo__ping(q='original')"}"""
            if ptc
            else '***CALL_TOOL demo__ping {"q":"original"}'
        )
        assert "pong" in await agent.send(command)
        assert peer.methods == ["tools/list", "resources/list", "tools/call"]
        assert peer.calls[0]["arguments"] == {"q": "original"}
        assert peer.call_tags == [pin]
        assert peer.call_headers[0].get("Mcp-Primitive-Tag") == pin
        assert agent.aggregator.get_tool_cache_states()[0].tool_tags == {"ping": "v2"}
        # The next model step gets the new definition, without rewriting the
        # original call or waiting for another user turn. Direct tools are relisted.
        result_message = next(m for m in agent.message_history if m.tool_results)
        assert ("<fastagent:tool-changes>" in (result_message.all_text() or "")) is ptc
        assert "<fastagent:tool-changes>" not in await agent.send("continue")
        assert peer.methods == ["tools/list", "resources/list", "tools/call"]


async def test_long_turn_and_standalone_execution_share_connection_catalog(
    peer: CatalogPeer,
) -> None:
    peer.ttl_ms = None
    # Reproduce 38 tool rounds plus the final response, not 39 direct list calls.
    script = [
        Prompt.assistant(
            "ping",
            stop_reason=LlmStopReason.TOOL_USE,
            tool_calls={str(i): CallToolRequest(params=CallToolRequestParams(name="demo__ping"))},
        )
        for i in range(39)
    ]
    playback = PlaybackLLM()
    await playback.generate(
        [*script[:38], Prompt.assistant("done", stop_reason=LlmStopReason.END_TURN)]
    )
    async with peer.agent() as agent:
        agent._llm = playback
        assert await agent.send("start", request_params=RequestParams(max_iterations=40)) == "done"
        assert Counter(peer.methods) == {
            "initialize": 1,
            "notifications/initialized": 1,
            "tools/list": 1,
            "resources/list": 1,
            "tools/call": 38,
        }
        peer.methods.clear()
        await agent.run_tools(script[-1])
        assert peer.methods == ["tools/call"]


async def test_explicit_refresh_replaces_the_connection_catalog_once(peer: CatalogPeer) -> None:
    peer.ttl_ms = None
    async with peer.agent() as agent:
        peer.methods.clear()
        peer.tool_name = "updated"
        assert [t.name for t in (await agent.list_tools()).tools] == ["demo__ping"]
        await execute_harness_command(agent, "/tools cache refresh demo")
        assert [t.name for t in (await agent.list_tools()).tools] == ["demo__updated"]
        for _ in range(2):
            assert await agent.send("***CALL_TOOL demo__updated {}") == "pong"
        assert peer.methods == ["tools/list", "resources/list", "tools/call", "tools/call"]


@pytest.mark.parametrize(
    ("ttl_ms", "tag", "bypass"),
    [
        pytest.param(0, "v1", False, id="zero-ttl-tagged"),
        pytest.param(None, None, False, id="legacy-untagged"),
        pytest.param(60_000, "v1", True, id="cache-disabled"),
    ],
)
async def test_new_connection_requires_fresh_listing(
    peer: CatalogPeer, ttl_ms: int | None, tag: str | None, bypass: bool
) -> None:
    peer.ttl_ms, peer.tag = ttl_ms, tag
    for _ in range(2):
        peer.methods.clear()
        async with peer.agent(bypass=bypass):
            assert peer.methods.count("tools/list") == 1
    assert not (peer.home / "cache" / "mcp-tools").exists()


@pytest.mark.parametrize("stale", ["unchanged", "accepted", "rejected"])
async def test_persisted_catalog_on_fresh_connection(peer: CatalogPeer, stale: str) -> None:
    peer.tag = "v1"
    async with peer.agent() as cold:
        assert await cold.send(PING) == "pong"
        assert peer.methods == ["server/discover", "tools/list", "resources/list", "tools/call"]
    peer.methods.clear()
    if stale != "unchanged":
        peer.tag = "v2"
        peer.stale_behavior = "rejected" if stale == "rejected" else "accepted"

    # New context, registry, agent, and SDK client. Only the cache directory survives.
    async with peer.agent() as warm:
        assert peer.methods == ["server/discover", "resources/list"]
        peer.methods.clear()
        first = await warm.send(PING)
        if stale == "rejected":
            assert "refreshed" in first.lower()
        else:
            assert first == "pong"
        expected = ["tools/call"]
        if stale != "unchanged":
            expected.extend(["tools/list", "resources/list"])
        assert peer.methods == expected
        assert peer.call_tags == ["v1", "v1"]
        assert peer.call_headers[-1]["Mcp-Primitive-Tag"] == "v1"

        # Only an explicit new user request should perform another invocation.
        peer.methods.clear()
        assert await warm.send(PING) == "pong"
        assert peer.methods == ["tools/call"]
        assert peer.call_tags[-1] == peer.tag

    if stale != "unchanged":
        # Verify the replacement reached disk, not just this agent's memory.
        peer.methods.clear()
        async with peer.agent() as next_agent:
            assert await next_agent.send(PING) == "pong"
            assert peer.methods == ["server/discover", "resources/list", "tools/call"]
            assert peer.call_tags[-1] == "v2"


async def test_stale_input_round_finishes_with_original_pin_before_refresh(
    peer: CatalogPeer,
) -> None:
    peer.tag = "opaque:v1"
    peer.stale_input_round = True
    async with peer.agent() as agent:
        peer.methods.clear()
        assert await agent.send(PING) == "pong"
        assert peer.methods == ["tools/call", "tools/call", "tools/list", "resources/list"]
        assert [call.get("requestState") for call in peer.calls] == [None, "resume"]
        assert peer.call_tags == ["opaque:v1", "opaque:v1"]
        assert agent.aggregator.get_tool_cache_states()[0].stale_signals == 1


async def test_dropped_tags_remove_persisted_listing(peer: CatalogPeer) -> None:
    peer.tag = "v1"
    async with peer.agent():
        pass
    peer.methods.clear()
    async with peer.agent() as agent:
        assert "tools/list" not in peer.methods
        peer.tag = None
        await execute_harness_command(agent, "/tools cache refresh demo")
        assert await agent.send(PING) == "pong"
        assert peer.call_tags == [None]
        assert not list((peer.home / "cache" / "mcp-tools").glob("*.json"))
    peer.methods.clear()
    async with peer.agent():
        assert peer.methods == ["server/discover", "tools/list", "resources/list"]


async def test_hydrated_schema_mirrors_headers_and_validates_output_without_relist(
    peer: CatalogPeer,
) -> None:
    peer.tag = "v1"
    peer.output_schema = {"type": "object", "required": ["count"]}
    async with peer.agent():
        pass
    peer.methods.clear()
    async with peer.agent() as warm:
        # A host call made by name alone must not acquire the cached tag.
        peer.stale_behavior = "ignore"
        peer.structured_content = {"count": 3}
        assert not (await warm.call_tool("demo__ping", {"q": "demo"})).is_error
        assert peer.call_headers[0]["Mcp-Param-Query"] == "demo"
        assert peer.call_tags == [None]
        peer.structured_content = {}
        bad = await warm.call_tool("demo__ping", {})
        assert bad.is_error
        assert "count" in str(bad.content)
        assert peer.methods == ["server/discover", "resources/list", "tools/call", "tools/call"]


@pytest.mark.parametrize("rejected", [False, True])
async def test_failed_stale_refresh_retries_listing_not_invocation(
    peer: CatalogPeer, rejected: bool
) -> None:
    peer.tag = "v1"
    async with peer.agent() as agent:
        peer.methods.clear()
        peer.tag = "v2"
        peer.stale_behavior = "rejected" if rejected else "accepted"
        peer.fail_next_list = True
        _, pins = await agent.list_tools_with_prepared_tags()
        result = await agent.aggregator.call_tool(
            "demo__ping", {}, prepared_tags=pins["demo__ping"]
        )
        assert result.is_error == rejected
        if rejected:
            assert "failed" in str(result.content)
            assert "have been refreshed" not in str(result.content)
        assert agent.aggregator.get_tool_cache_states()[0].tool_tags == {"ping": "v1"}
        assert peer.methods == ["tools/call", "tools/list"]
        assert not list((peer.home / "cache" / "mcp-tools").glob("*.json"))
        peer.methods.clear()
        assert await agent.send(PING) == "pong"
        assert peer.methods == ["tools/list", "resources/list", "tools/call"]
        assert peer.call_tags == ["v1", "v2"]


def _tool_def(
    name: str,
    desc: str = "Original ping",
    *,
    param: str = "q",
    ptype: str = "string",
    req: bool = False,
    tag: str | None = None,
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": {param: {"type": ptype}}}
    if req:
        schema["required"] = [param]
    meta = {"_meta": {PRIMITIVE_TAG: tag}} if tag is not None else {}
    return {"name": name, "description": desc, "inputSchema": schema, **meta}


def _sandbox_cmd(code: str) -> str:
    return "***CALL_TOOL exec_sandbox " + json.dumps({"code": code})


def _changes_block(agent: McpAgent, reply: str) -> str | None:
    pattern = r"<fastagent:tool-changes>.*?</fastagent:tool-changes>"
    last_user = [m for m in agent.message_history if m.role == "user"][-1].all_text() or ""
    blocks = re.findall(pattern, reply, flags=re.DOTALL)
    assert blocks == re.findall(pattern, last_user, flags=re.DOTALL)
    assert reply.count("<fastagent:tool-changes>") == len(blocks) <= 1
    if not blocks:
        return None
    (block,) = blocks
    names = re.findall(r"^async def (\w+)\(|^- `(\w+)`$", block, flags=re.MULTILINE)
    disclosed = [updated or removed for updated, removed in names]
    assert len(disclosed) == len(set(disclosed)), disclosed
    return block


async def _surface_state(agent: McpAgent) -> dict[str, tuple[bool, bool, str | None]]:
    surface = await agent.cached_tool_surface()
    return {
        tool.python_name: (tool.seen, tool.changed, tool.stub)
        for tool in surface.programmatic_functions()
        if tool.python_name is not None
    }


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
@pytest.mark.parametrize("rejected", [False, True], ids=["accepted-stale", "mismatch"])
async def test_stale_call_discloses_only_the_revised_seen_tool(
    peer: CatalogPeer, rejected: bool
) -> None:
    peer.tools = [_tool_def("ping", tag="p1"), _tool_def("hidden", tag="h1")]
    async with peer.agent(ptc=True, ptc_search_forced=True) as agent:
        await agent.send(_sandbox_cmd("print(await search_tools(query='ping', limit=1))"))
        peer.methods.clear()
        peer.tools = [_tool_def("ping", "Revised", tag="p2"), _tool_def("hidden", tag="h2")]
        peer.stale_behavior = "rejected" if rejected else "accepted"

        reply = await agent.send(_sandbox_cmd("print(await demo__ping())"))
        assert ("did not run" if rejected else "pong") in reply
        assert peer.methods == ["tools/call", "tools/list", "resources/list"]
        assert peer.call_tags == ["p1"]
        result = next(m for m in reversed(agent.message_history) if m.tool_results)
        text = result.all_text() or ""
        assert text.count("<fastagent:tool-changes>") == 1
        assert text.count("async def demo__ping(") == 1 and "Revised" in text
        assert "demo__hidden" not in text
        assert "tool-changes" not in await agent.send("continue")
        assert peer.call_tags == ["p1"]


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
@pytest.mark.parametrize(
    ("ttl_ms", "updated_ping", "expect_notice", "call_code"),
    [
        pytest.param(60_000, _tool_def("ping", tag="p2"), True, "demo__ping(q='a')", id="tag-only"),
        pytest.param(
            60_000,
            _tool_def("ping", "Revised", tag="p1"),
            True,
            "demo__ping(q='a')",
            id="reused-tag",
        ),
        pytest.param(
            None, _tool_def("ping", "Clarified"), True, "demo__ping(q='a')", id="untagged-desc"
        ),
        pytest.param(
            None,
            _tool_def("ping", param="n", ptype="integer", req=True),
            True,
            "demo__ping(n=2)",
            id="untagged-sig",
        ),
        pytest.param(
            60_000,
            _tool_def("ping", tag="p1"),
            False,
            "demo__ping(q='a')",
            id="only-unseen-changed",
        ),
    ],
)
async def test_ptc_seen_tool_change_notice(
    peer: CatalogPeer,
    ttl_ms: int | None,
    updated_ping: dict[str, Any],
    expect_notice: bool,
    call_code: str,
) -> None:
    peer.ttl_ms = ttl_ms
    tagged = ttl_ms is not None
    peer.tools = [
        _tool_def("ping", tag="p1" if tagged else None),
        _tool_def("hidden", "Never searched", tag="h1" if tagged else None),
    ]
    async with peer.agent(ptc=True, ptc_search_forced=True) as agent:
        startup = ["server/discover"] if tagged else ["initialize", "notifications/initialized"]
        assert peer.methods == [*startup, "tools/list", "resources/list"]
        peer.methods.clear()

        await agent.send(_sandbox_cmd("print(await search_tools(query='ping'))"))
        assert peer.methods == []
        state = await _surface_state(agent)
        assert {k: v[:2] for k, v in state.items()} == {
            "demo__ping": (True, False),
            "demo__hidden": (False, False),
        }

        peer.tools = [
            updated_ping,
            _tool_def("hidden", "Changed unseen", tag="h2" if tagged else None),
        ]
        await execute_harness_command(agent, "/tools cache refresh demo")
        assert peer.methods == ["tools/list", "resources/list"]
        peer.methods.clear()

        before = await _surface_state(agent)
        assert before["demo__ping"][:2] == ((False, True) if expect_notice else (True, False))
        assert before["demo__hidden"][:2] == (False, False)

        block = _changes_block(agent, await agent.send("continue"))
        assert peer.methods == []
        if expect_notice:
            stub = before["demo__ping"][2]
            assert block is not None and stub and stub in block
            assert "Updated" in block and "Removed" not in block and "demo__hidden" not in block
            assert "p2" not in block
            assert (await _surface_state(agent))["demo__ping"][:2] == (True, False)
            assert _changes_block(agent, await agent.send("again")) is None
            assert peer.methods == []
        else:
            assert block is None

        assert "pong" in await agent.send(_sandbox_cmd(f"print(await {call_code})"))
        assert peer.methods == ["tools/call"]
        assert peer.call_tags == [updated_ping.get("_meta", {}).get(PRIMITIVE_TAG)]


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
async def test_ptc_seen_removal_and_combined_update_dedup(peer: CatalogPeer) -> None:
    peer.tools = [
        _tool_def("ping", tag="p1"),
        _tool_def("drop", "Removable tool", tag="d1"),
        _tool_def("hidden", "Never searched", tag="h1"),
    ]
    async with peer.agent(ptc=True, ptc_search_forced=True) as agent:
        assert peer.methods == ["server/discover", "tools/list", "resources/list"]
        peer.methods.clear()

        code = "print(await search_tools(query='ping'))\nprint(await search_tools(query='drop'))"
        await agent.send(_sandbox_cmd(code))
        assert peer.methods == []
        assert {k: v[:2] for k, v in (await _surface_state(agent)).items()} == {
            "demo__ping": (True, False),
            "demo__drop": (True, False),
            "demo__hidden": (False, False),
        }

        peer.tools = [
            _tool_def("ping", "Updated ping", param="n", ptype="integer", req=True, tag="p2")
        ]
        await execute_harness_command(agent, "/tools cache refresh demo")
        assert peer.methods == ["tools/list", "resources/list"]
        peer.methods.clear()

        before = await _surface_state(agent)
        assert before["demo__ping"][:2] == (False, True)
        assert "demo__drop" not in before and "demo__hidden" not in before

        block = _changes_block(agent, await agent.send("after removal"))
        assert peer.methods == []
        stub = before["demo__ping"][2]
        assert block is not None and stub and stub in block
        assert "Updated" in block and "Removed" in block and "demo__drop" in block
        assert "demo__hidden" not in block
        assert (await _surface_state(agent))["demo__ping"][:2] == (True, False)
        assert _changes_block(agent, await agent.send("still gone")) is None
        assert peer.methods == []


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
async def test_progressive_disclosure_across_catalog_revisions(peer: CatalogPeer) -> None:
    """Only the definitions actually shown to this model can become dirty."""

    def tool(name: str, revision: int) -> dict[str, Any]:
        return _tool_def(name, f"{name} edition {revision}", tag=f"{name}-{revision}")

    alpha, beta, gamma, hidden = [tool(name, 1) for name in ("alpha", "beta", "gamma", "hidden")]
    peer.tools = [alpha, beta, gamma, hidden]
    async with peer.agent(ptc=True, ptc_search_forced=True) as agent:
        peer.methods.clear()

        async def publish(*tools: dict[str, Any]) -> None:
            peer.tools = list(tools)
            await execute_harness_command(agent, "/tools cache refresh demo")
            assert peer.methods == ["tools/list", "resources/list"]
            peer.methods.clear()

        async def search(name: str, edition: int) -> None:
            reply = await agent.send(
                _sandbox_cmd(f"print(await search_tools(query='{name}', limit=1))")
            )
            assert re.findall(r"async def (\w+)\(", reply) == [f"demo__{name}"]
            assert f"{name} edition {edition}" in reply
            assert peer.methods == []

        async def state(*, clean: str = "", dirty: str = "", unseen: str = "") -> None:
            actual = await _surface_state(agent)
            assert {name: flags[:2] for name, flags in actual.items()} == {
                **{f"demo__{n}": (True, False) for n in clean.split()},
                **{f"demo__{n}": (False, True) for n in dirty.split()},
                **{f"demo__{n}": (False, False) for n in unseen.split()},
            }

        async def step(*, updated: str = "", removed: str = "") -> str:
            reply = await agent.send("continue")
            block = _changes_block(agent, reply)
            assert (block is not None) == bool(updated or removed)
            # Compare the complete turn, not just the first matching stub in a notice.
            assert Counter(re.findall(r"async def demo__(\w+)\(", reply)) == Counter(
                updated.split()
            )
            assert Counter(re.findall(r"^- `demo__(\w+)`$", reply, re.MULTILINE)) == Counter(
                removed.split()
            )
            assert "demo__hidden" not in reply
            assert peer.methods == []
            return block or ""

        await step()
        await state(unseen="alpha beta gamma hidden")
        await search("alpha", 1)
        await state(clean="alpha", unseen="beta gamma hidden")
        await search("beta", 1)
        await state(clean="alpha beta", unseen="gamma hidden")

        alpha, gamma = tool("alpha", 2), tool("gamma", 2)
        await publish(alpha, beta, gamma, hidden)
        await state(clean="beta", dirty="alpha", unseen="gamma hidden")
        await execute_harness_command(agent, "/tools")
        await state(clean="beta", dirty="alpha", unseen="gamma hidden")
        assert "alpha edition 2" in await step(updated="alpha")
        await state(clean="alpha beta", unseen="gamma hidden")
        await search("gamma", 2)

        # Rotate every tag without changing any description or signature.
        alpha, beta, gamma, hidden = [
            {**item, "_meta": {PRIMITIVE_TAG: f"rotated-{item['name']}"}}
            for item in (alpha, beta, gamma, hidden)
        ]
        await publish(alpha, beta, gamma, hidden)
        await state(dirty="alpha beta gamma", unseen="hidden")
        block = await step(updated="alpha beta gamma")
        for description in ("alpha edition 2", "beta edition 1", "gamma edition 2"):
            assert block.count(description) == 1
        await state(clean="alpha beta gamma", unseen="hidden")
        await step()

        # A different return shape matters even without a new tag or input signature.
        alpha = {
            **alpha,
            "outputSchema": {"type": "object", "properties": {"net_total": {"type": "number"}}},
        }
        await publish(alpha, beta, gamma, hidden)
        await state(dirty="alpha", clean="beta gamma", unseen="hidden")
        assert "net_total" in await step(updated="alpha")
        await step()

        # Remove two known tools and one unknown, then restore the same versions.
        await publish(alpha)
        await state(clean="alpha")
        await step(removed="beta gamma")
        await step()
        await publish(alpha, beta, gamma, hidden)
        await state(clean="alpha", dirty="beta gamma", unseen="hidden")
        restored = await step(updated="beta gamma")
        assert "beta edition 1" in restored and "gamma edition 2" in restored
        await state(clean="alpha beta gamma", unseen="hidden")
        await step()


@pytest.mark.parametrize("bypass", [False, True])
async def test_zero_ttl_turn_policy_checks_again_next_turn(peer: CatalogPeer, bypass: bool) -> None:
    peer.ttl_ms = 0
    peer.tag = "v1"
    async with peer.agent(zero_ttl_policy="turn", bypass=bypass) as agent:
        assert peer.methods.count("tools/list") == 1
        for tag in ("v1", "v2"):
            peer.tag = tag
            peer.methods.clear()
            assert await agent.send(PING) == "pong"
            assert peer.methods == ["tools/list", "resources/list", "tools/call"] + (
                ["tools/list", "resources/list"] if bypass else []
            )
            assert peer.call_tags[-1] == tag
        report = await execute_harness_command(agent, "/mcp cache")
        assert "ttlMs: 0ms" in report
        assert ("policy: every step" if bypass else "policy: per turn") in report
        # Standalone reads do not share a turn, and no zero-TTL snapshot is persisted.
        peer.methods.clear()
        await agent.list_tools()
        await agent.list_tools()
        assert peer.methods.count("tools/list") == 2
    peer.methods.clear()
    async with peer.agent(zero_ttl_policy="turn"):
        assert peer.methods.count("tools/list") == 1


@pytest.mark.parametrize("ttl_ms", [None, 0, 60_000])
async def test_catalog_follows_transparent_client_replacement(
    peer: CatalogPeer, ttl_ms: int | None
) -> None:
    peer.ttl_ms = ttl_ms
    async with peer.agent() as agent:
        assert [t.name for t in (await agent.list_tools()).tools] == ["demo__ping"]
        # Drop only the runtime. The next capabilities request opens a new
        # client under the same logical attachment, without explicit reattach.
        manager = agent.aggregator._require_connection_manager()
        await manager.disconnect_server("demo")
        peer.tool_name = "updated"
        peer.methods.clear()
        assert await agent.aggregator.get_capabilities("demo") is not None
        for _ in range(2):
            assert [t.name for t in (await agent.list_tools()).tools] == ["demo__updated"]
        assert peer.methods.count("tools/list") == 1


async def test_zero_ttl_default_lists_once_until_refresh_or_reconnect(
    peer: CatalogPeer,
) -> None:
    peer.ttl_ms = 0
    peer.tag = "v1"
    async with peer.agent() as agent:
        assert peer.methods.count("tools/list") == 1
        peer.methods.clear()
        for _ in range(3):
            assert await agent.send(PING) == "pong"
            await agent.list_tools()
        report = await execute_harness_command(agent, "/mcp cache")
        assert "ttlMs: 0ms" in report and "policy: per connection" in report
        assert peer.methods == ["tools/call"] * 3

        peer.tag = "v2"
        await execute_harness_command(agent, "/tools cache refresh demo")
        assert await agent.send(PING) == "pong"
        assert peer.methods[3:] == ["tools/list", "resources/list", "tools/call"]
        assert peer.call_tags == ["v1", "v1", "v1", "v2"]

    peer.methods.clear()
    async with peer.agent() as fresh:
        assert await fresh.send(PING) == "pong"
        assert peer.methods.count("tools/list") == 1


async def test_local_status_preserves_runtime_attachment_before_startup(peer: CatalogPeer) -> None:
    peer.capabilities["prompts"] = {}
    peer.tag = "p1"
    servers = {
        "cold": MCPServerSettings(url="https://cold.invalid/mcp"),
        "managed": MCPServerSettings(url="https://managed.invalid/mcp", management="provider"),
    }
    settings = Settings(home=str(peer.home), mcp=MCPSettings(servers=servers))
    registry = ServerRegistry(config=settings)
    context = Context(config=settings, server_registry=registry)
    agent = McpAgent(AgentConfig("probe", servers=list(servers)), context=context)
    # Start the connection manager without entering the aggregator (which loads all servers).
    async with MCPConnectionManager(registry, context=context) as manager:
        agent.aggregator._persistent_connection_manager = manager
        await agent.attach_mcp_server(
            server_name="runtime",
            server_config=MCPServerSettings(
                name="runtime", url="https://catalog.invalid/mcp", protocol_mode="modern"
            ),
        )
        assert not agent.aggregator.initialized
        peer.methods.clear()
        statuses = await agent.get_local_server_status()
        assert peer.methods == []
        assert not agent.aggregator.initialized
        assert set(statuses) == {"cold", "managed", "runtime"}
        assert statuses["cold"].is_connected is False
        assert statuses["managed"].is_connected is True
        runtime = statuses["runtime"]
        assert runtime.is_connected
        assert runtime.endpoint == "https://catalog.invalid/mcp"
        assert runtime.protocol_version == LATEST_PROTOCOL_VERSION
        assert runtime.server_capabilities is not None
        assert runtime.server_capabilities.prompts is not None
        assert runtime.server_capabilities.resources is not None
        assert runtime.tool_cache and runtime.tool_cache.persisted is True


async def test_registry_only_alias_matches_direct_tool_context(peer: CatalogPeer) -> None:
    from fast_agent.ui.live.sheet_host import KeyEvent

    settings = Settings(home=str(peer.home), ptc=ProgrammaticToolCallingSettings(enabled=False))
    registry = ServerRegistry(config=settings)
    registry.register_card(
        "internal",
        MCPServerSettings(
            name="visible", url="https://catalog.invalid/mcp", protocol_mode="modern"
        ),
    )
    context = Context(config=settings, server_registry=registry)
    async with McpAgent(AgentConfig("probe", servers=["internal"]), context=context) as agent:
        peer.methods.clear()
        for statuses in (await agent.get_local_server_status(), await agent.get_server_status()):
            assert list(statuses) == ["visible"]
            assert statuses["visible"].server_name == "visible"
            assert statuses["visible"].server_key == "internal"
        assert await agent.cached_mcp_tool_context() == {"internal": ToolContextCounts(upfront=1)}
        sheet = await _open_live_cache(agent)
        step = sheet.handle(KeyEvent("tab"))
        assert step and step.effect
        await step.effect()
        frame = sheet.frame()
        assert frame.title == "mcp · visible"
        assert len(frame.rows) == 1 and frame.rows[0].label.endswith("ping")
        assert peer.methods == []


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
@pytest.mark.parametrize("search", [False, True])
async def test_cached_ptc_context_counts_shared_tools_once(peer: CatalogPeer, search: bool) -> None:
    shared = _tool_def("shared")
    shared["_meta"] = {"fast_agent": {"ptc": {"expose": "both"}}}
    peer.tools = [shared, _tool_def("direct"), _tool_def("nested")]
    async with peer.agent(
        ptc=True, ptc_search_forced=search, direct_tools=["demo__direct"]
    ) as agent:
        peer.methods.clear()
        surface = await agent.cached_tool_surface()
        assert sum(item.tool.name == "demo__shared" for item in surface.tools) == 2
        # Both directly callable tools stay upfront; only the nested-only stub can be deferred.
        expected = (
            ToolContextCounts(unseen=1, upfront=2) if search else ToolContextCounts(upfront=3)
        )
        assert await agent.cached_mcp_tool_context() == {"demo": expected}
        assert peer.methods == []


async def _open_live_cache(agent: McpAgent) -> McpServerSheet:
    from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.picker_sheets import McpServerSheet

    opened: list[McpServerSheet] = []

    async def capture(sheet: Any) -> None:
        opened.append(sheet)

    store = SessionActivityStore()
    io = LiveCommandIO(store=store, agent_name=agent.name, run_sheet_callback=capture)
    await dispatch_live_slash_command(
        "/mcp cache",
        prompt_provider=SimpleNamespace(_agent=lambda name: agent),
        current_agent=agent.name,
        available_agents=[agent.name],
        io=io,
        store=store,
    )
    (sheet,) = opened
    assert isinstance(sheet, McpServerSheet)
    return sheet


async def test_provider_name_cannot_silently_select_a_local_cache(peer: CatalogPeer) -> None:
    peer.tag = "v1"
    provider = MCPServerSettings(url="https://provider.invalid", management="provider")
    settings = Settings(home=str(peer.home), mcp=MCPSettings(servers={"docs": provider}))
    registry = ServerRegistry(config=settings)
    card = MCPServerSettings(name="docs", url="https://catalog.invalid/mcp", protocol_mode="modern")
    registry.register_card("internal", card)
    assert settings.mcp is not None
    settings.mcp.servers["internal"] = card
    context = Context(config=settings, server_registry=registry)
    config = AgentConfig("probe", servers=["internal", "docs"])
    async with McpAgent(config, context=context) as agent:
        assert "Ambiguous" in await execute_harness_command(agent, "/mcp cache clear docs")
        result = await execute_harness_command(agent, '/tools cache clear "docs [docs]"')
        assert "not attached" in result
        local = (await agent.get_local_server_status())["docs [internal]"]
        assert local.tool_cache and local.tool_cache.persisted


@pytest.mark.parametrize("other_key, other_name", [("docs", "wiki"), ("second", "docs")])
async def test_cache_controls_preserve_registry_identity(
    peer: CatalogPeer, other_key: str, other_name: str
) -> None:
    from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent

    settings = Settings(home=str(peer.home), ptc=ProgrammaticToolCallingSettings(enabled=False))
    registry = ServerRegistry(config=settings)
    peer.tag = "v1"
    servers = {"internal": "docs", other_key: other_name}
    for key, name in servers.items():
        registry.register_card(
            key,
            MCPServerSettings(
                name=name, url=f"https://catalog.invalid/{key}", protocol_mode="modern"
            ),
        )
    context = Context(config=settings, server_registry=registry)
    async with McpAgent(AgentConfig("probe", servers=list(servers)), context=context) as agent:
        peer.methods.clear()
        sheet = await _open_live_cache(agent)
        assert sheet.frame().title == "mcp · docs [internal]"
        assert set(await agent.cached_mcp_tool_context()) == set(servers)
        sheet.handle(TextEvent("m"))
        step = sheet.handle(TextEvent("b"))
        assert step and step.effect
        await step.effect()
        assert "docs [internal]" in sheet.frame().status
        sheet.handle(TextEvent("]"))
        assert sheet.frame().title == f"mcp · {other_name} [{other_key}]"

        def modes() -> dict[str, str]:
            return {s.server_name: s.mode for s in agent.aggregator.get_tool_cache_states()}

        expected = {"internal": "bypass", other_key: "ttl"}
        assert modes() == expected
        warning = await execute_harness_command(agent, "/mcp cache mode optimistic docs")
        assert "Ambiguous" in warning and "internal" in warning
        assert modes() == expected
        await execute_harness_command(
            agent, f'/tools cache mode optimistic "{other_name} [{other_key}]"'
        )
        assert modes() == {"internal": "bypass", other_key: "optimistic"}
        assert peer.methods == []

        # An already queued action must not fall back to the remaining server's alias.
        clear = sheet.handle(KeyEvent("ctrl_d"))
        assert clear and clear.effect
        await agent.detach_mcp_server(other_key)
        with pytest.raises(ValueError, match="not attached"):
            await clear.effect()
        # The detached definition still shares the inventory's namespace.
        statuses = await agent.get_local_server_status()
        assert list(statuses) == ["docs [internal]"]
        remaining = statuses["docs [internal]"]
        assert remaining.server_key == "internal"
        assert remaining.tool_cache and remaining.tool_cache.persisted


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
async def test_live_cache_inspector_separates_disk_catalog_and_disclosure(
    peer: CatalogPeer,
) -> None:
    from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent

    peer.tools = [_tool_def("ping", tag="p1"), _tool_def("hidden", tag="h1")]
    async with peer.agent(ptc=True, ptc_search_forced=True) as agent:
        await agent.send(_sandbox_cmd("print(await search_tools(query='ping', limit=1))"))
        peer.methods.clear()
        sheet = await _open_live_cache(agent)
        frame = sheet.frame()
        assert frame.tabs[frame.active_tab].key == "cache"

        def details() -> str:
            detail = sheet.frame().detail
            assert detail is not None
            return " ".join(" ".join(line.plain for line in detail.lines).split())

        async def run(event: KeyEvent | TextEvent) -> None:
            step = sheet.handle(event)
            assert step and step.effect
            await step.effect()

        assert "current 1 changed 0 unseen 1" in details()
        assert "stored on disk" in details()
        assert peer.methods == []
        peer.tools[0] = _tool_def("ping", "Revised", tag="p2")
        await run(KeyEvent("ctrl_r"))
        assert peer.methods == ["tools/list", "resources/list"]
        peer.methods.clear()
        assert "current 0 changed 1 unseen 1" in details()
        await run(KeyEvent("ctrl_d"))
        assert "not on disk" in details()
        assert "current 0 changed 1 unseen 1" in details()
        await run(KeyEvent("ctrl_d"))
        assert "no disk entry" in sheet.frame().status
        sheet.handle(TextEvent("m"))
        await run(TextEvent("o"))
        assert "mode optimistic" in details()
        assert peer.methods == []
        assert "Revised" in (_changes_block(agent, await agent.send("continue")) or "")
        assert peer.methods == []


@pytest.mark.skipif(os.name != "posix", reason="PTC requires POSIX")
async def test_live_server_tools_are_local_and_handoff_focus_to_staging(peer: CatalogPeer) -> None:
    from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
    from fast_agent.ui.live.model import SessionActivityStore
    from fast_agent.ui.live.picker_sheets import McpServerSheet, ToolCapabilitySheet
    from fast_agent.ui.live.sheet_host import KeyEvent, TextEvent

    shared = _tool_def("shared")
    shared["_meta"] = {"fast_agent": {"ptc": {"expose": "both"}}}
    peer.tools = [shared, _tool_def("direct"), _tool_def("nested")]
    async with peer.agent(ptc=True, ptc_search_forced=True, direct_tools=["demo__direct"]) as agent:
        peer.methods.clear()
        inspected: list[str] = []
        focused: list[str] = []
        shared_badges: list[str] = []

        async def browse(sheet: Any) -> Any:
            if isinstance(sheet, McpServerSheet):
                sheet.handle(KeyEvent("enter"))
                for _ in sheet.frame().tabs:
                    frame = sheet.frame()
                    if frame.tabs[frame.active_tab].key == "tools":
                        break
                    step = sheet.handle(KeyEvent("tab"))
                    if step and step.effect:
                        await step.effect()
                step = sheet.handle(KeyEvent("ctrl_r"))
                assert step and step.effect
                await step.effect()
                frame = sheet.frame()
                inspected.extend(row.label for row in frame.rows)
                shared_badges.extend(row.badge for row in frame.rows if "shared" in row.label)
                for row in frame.rows:
                    if "nested" in row.label:
                        break
                    sheet.handle(KeyEvent("down"))
                step = sheet.handle(TextEvent("t"))
            else:
                assert isinstance(sheet, ToolCapabilitySheet)
                frame = sheet.frame()
                focused.append(frame.rows[frame.cursor].label)
                step = sheet.handle(KeyEvent("enter"))
            assert step and step.done
            return step.result

        store = SessionActivityStore()
        io = LiveCommandIO(store=store, agent_name=agent.name, run_sheet_callback=browse)
        result = await dispatch_live_slash_command(
            "/mcp",
            prompt_provider=SimpleNamespace(_agent=lambda name: agent),
            current_agent=agent.name,
            available_agents=[agent.name],
            io=io,
            store=store,
        )
        assert len(inspected) == 3
        assert sorted(label.split("_")[-1] for label in inspected) == ["direct", "nested", "shared"]
        assert len(shared_badges) == 1 and "API" in shared_badges[0] and "code" in shared_badges[0]
        assert len(focused) == 1 and "nested" in focused[0]
        assert result.tool_staging and result.tool_staging.added == tuple(focused)
        assert peer.methods == []
