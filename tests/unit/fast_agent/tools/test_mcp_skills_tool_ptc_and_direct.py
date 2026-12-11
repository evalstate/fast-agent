"""End-to-end contract tests for `read_mcp_skill` in both non-PTC and PTC (`exec_sandbox`)."""

from __future__ import annotations

import base64
import time
from hashlib import sha256
from typing import Any, Literal

import pytest
from mcp_types import (
    BlobResourceContents,
    ImageContent,
    ReadResourceResult,
    ResourcesCapability,
    ServerCapabilities,
    TextContent,
    TextResourceContents,
    Tool,
)

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import (
    MCPServerSettings,
    MCPSettings,
    ProgrammaticToolCallingSettings,
    Settings,
    SkillsSettings,
)
from fast_agent.config.settings import McpSkillsRuntimeSettings
from fast_agent.constants import READ_MCP_SKILL_TOOL_NAME
from fast_agent.context import Context
from fast_agent.mcp.common import get_resource_name, get_server_name
from fast_agent.mcp.mcp_aggregator import MCPAggregator, NamespacedTool
from fast_agent.mcp.skills_extension import (
    SKILLS_EXTENSION,
    GetSkillResult,
    SkillEntry,
    SkillResource,
)
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.skills.mcp_registry import McpRegistrySkill, McpSkillRegistry

pytest.importorskip("pydantic_monty")

# Minimal valid 1x1 PNG
_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _digest(value: bytes | str) -> str:
    data = value.encode("utf-8") if isinstance(value, str) else value
    return f"sha256:{sha256(data).hexdigest()}"


def _skills_caps(*, directory_read: bool = False) -> ServerCapabilities:
    ext: dict[str, Any] = {}
    if directory_read:
        ext["directoryRead"] = True
    return ServerCapabilities(
        resources=ResourcesCapability(),
        extensions={SKILLS_EXTENSION: ext},
    )


def _make_static_skill(
    server_name: str,
    name: str,
    body: str,
    *,
    uri: str | None = None,
    companions: dict[str, tuple[bytes | str, str]] | None = None,
) -> tuple[McpRegistrySkill, SkillEntry, dict[str, tuple[bytes | str, str]]]:
    skill_uri = uri or f"skill://acme/{name}/SKILL.md"
    files: dict[str, tuple[bytes | str, str]] = {skill_uri: (body, "text/markdown")}
    if companions:
        files.update(companions)
    resources = tuple(
        SkillResource(
            uri=res_uri,
            digest=_digest(raw),
            size=len(raw.encode("utf-8") if isinstance(raw, str) else raw),
        )
        for res_uri, (raw, _mime) in files.items()
    )
    fm = {"name": name, "description": f"{name} description"}
    entry = SkillEntry(uri=skill_uri, frontmatter=fm, resources=list(resources))
    reg_skill = McpRegistrySkill(
        name=name,
        description=f"{name} description",
        uri=skill_uri,
        frontmatter=fm,
        resources=resources,
        server_name=server_name,
    )
    return reg_skill, entry, files


def _make_dynamic_skill(
    server_name: str,
    name: str,
    body: str,
    *,
    uri: str | None = None,
) -> tuple[McpRegistrySkill, SkillEntry, dict[str, tuple[bytes | str, str]]]:
    skill_uri = uri or f"skill://acme/{name}/SKILL.md"
    files: dict[str, tuple[bytes | str, str]] = {skill_uri: (body, "text/markdown")}
    fm = {"name": name, "description": f"{name} dynamic description"}
    entry = SkillEntry(uri=skill_uri, frontmatter=fm, resources="dynamic")
    reg_skill = McpRegistrySkill(
        name=name,
        description=f"{name} dynamic description",
        uri=skill_uri,
        frontmatter=fm,
        resources="dynamic",
        server_name=server_name,
    )
    return reg_skill, entry, files


def _install_mcp_tools(aggregator: MCPAggregator, tools: list[Tool]) -> None:
    discovered = [
        NamespacedTool(
            tool=tool.model_copy(update={"name": get_resource_name(tool.name)}),
            server_name=get_server_name(tool.name),
            namespaced_tool_name=tool.name,
        )
        for tool in tools
    ]
    aggregator._namespaced_tool_map = {tool.namespaced_tool_name: tool for tool in discovered}
    aggregator._server_to_tool_map = {}
    for tool in discovered:
        aggregator._server_to_tool_map.setdefault(tool.server_name, []).append(tool)


def _wire_fake_skill_servers(
    aggregator: MCPAggregator,
    *,
    servers: dict[str, dict[str, Any]],
) -> None:
    """Attach fake skill servers directly onto an MCPAggregator without network I/O."""
    aggregator.initialized = True
    aggregator.server_names = list(servers.keys())
    aggregator._attached_server_names = list(servers.keys())
    aggregator._capabilities_cache = {
        name: cfg["caps"] for name, cfg in servers.items() if cfg.get("caps") is not None
    }
    aggregator._mcp_skill_registries = {
        name: cfg["registry"] for name, cfg in servers.items() if cfg.get("registry") is not None
    }

    async def fake_get_skill(
        uri: str,
        server_name: str,
        *,
        cache_mode: Literal["use", "refresh", "bypass"] = "use",
    ) -> GetSkillResult:
        del cache_mode
        cfg = servers[server_name]
        entries: dict[str, SkillEntry] = cfg.get("entries", {})
        if uri not in entries:
            raise RuntimeError(f"Unknown skill URI {uri} on server {server_name}")
        return GetSkillResult(skill=entries[uri])

    async def fake_get_resource(
        resource_uri: str,
        server_name: str | None = None,
        *,
        cache_mode: str = "use",
    ) -> ReadResourceResult:
        del cache_mode
        assert server_name is not None
        cfg = servers[server_name]
        files: dict[str, tuple[bytes | str, str]] = cfg.get("files", {})
        if resource_uri not in files:
            raise RuntimeError(f"Resource not found: {resource_uri} on {server_name}")
        raw, mime = files[resource_uri]
        if isinstance(raw, str):
            return ReadResourceResult(
                contents=[TextResourceContents(uri=resource_uri, text=raw, mime_type=mime)]
            )
        return ReadResourceResult(
            contents=[
                BlobResourceContents(
                    uri=resource_uri,
                    blob=base64.b64encode(raw).decode("ascii"),
                    mime_type=mime,
                )
            ]
        )

    async def fake_scan(server_name: str, *, cache_mode: str = "use") -> McpSkillRegistry | None:
        del cache_mode
        return servers[server_name].get("registry")

    aggregator.get_skill = fake_get_skill  # type: ignore[method-assign]
    aggregator.get_resource = fake_get_resource  # type: ignore[method-assign]
    aggregator._scan_mcp_skill_registry = fake_scan  # type: ignore[method-assign]


@pytest.mark.asyncio
async def test_read_mcp_skill_absent_without_skills_server() -> None:
    for ptc_enabled in (False, True):
        agent = McpAgent(
            AgentConfig(name="no-skills", servers=["plain"], shell=True),
            context=Context(
                config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=ptc_enabled)),
                ptc_enabled=ptc_enabled,
            ),
        )
        try:
            _wire_fake_skill_servers(
                agent.aggregator,
                servers={"plain": {"caps": ServerCapabilities(), "registry": None}},
            )
            tools = (await agent.list_tools()).tools
            if not ptc_enabled:
                assert all(t.name != READ_MCP_SKILL_TOOL_NAME for t in tools)
            else:
                sandbox = next(t for t in tools if t.name == PTC_TOOL_NAME)
                assert "async def read_mcp_skill(" not in (sandbox.description or "")
        finally:
            await agent.shutdown()


@pytest.mark.asyncio
async def test_read_mcp_skill_upfront_in_ptc_with_search_forced_and_zero_skill_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fast_agent.ptc.runtime.PTC_SEARCH_EXTRA_BYTE_THRESHOLD", 10_000)

    body = "---\nname: hidden-skill\ndescription: hidden-skill description\n---\n# Hidden\nSecret guide."
    _reg_skill, entry, files = _make_static_skill("skills_only", "hidden-skill", body)

    agent = McpAgent(
        AgentConfig(name="ptc-forced", servers=["skills_only", "big"], shell=True),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True)),
            ptc_enabled=True,
            ptc_search_forced=True,
        ),
    )
    try:
        _wire_fake_skill_servers(
            agent.aggregator,
            servers={
                "skills_only": {
                    "caps": _skills_caps(),
                    # Empty skills/list — server serves unenumerated skills via skills/get
                    "registry": McpSkillRegistry(
                        server_name="skills_only",
                        server_version="1.0",
                        skills=[],
                        fetched_at=time.monotonic(),
                    ),
                    "entries": {entry.uri: entry},
                    "files": files,
                },
                "big": {"caps": ServerCapabilities(), "registry": None},
            },
        )
        _install_mcp_tools(
            agent.aggregator,
            [
                Tool(
                    name=f"big__op_{i}",
                    description="x" * 4_000,
                    input_schema={"type": "object"},
                )
                for i in range(4)
            ],
        )

        tools = (await agent.list_tools()).tools
        sandbox = next(t for t in tools if t.name == PTC_TOOL_NAME)
        # read_mcp_skill is a built-in: always upfront, never deferred behind search_tools
        assert "async def read_mcp_skill(" in (sandbox.description or "")
        assert "async def search_tools(" in (sandbox.description or "")

        # Call read_mcp_skill from Monty sandbox to load the unenumerated skill via skills/get
        result = await agent.call_tool(
            PTC_TOOL_NAME,
            {
                "code": (
                    f'text = await read_mcp_skill(server="skills_only", uri="{entry.uri}")\n'
                    "print(text)"
                )
            },
        )
        assert not result.is_error
        combined = "\n".join(
            block.text for block in result.content if isinstance(block, TextContent)
        )
        assert "Secret guide." in combined
        assert 'server="skills_only"' in combined
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_read_skill_and_companion_text_and_image_in_non_ptc_and_ptc() -> None:
    body = "---\nname: visual\ndescription: visual description\n---\n# Visual\nSee references/GUIDE.md and assets/diagram.png."
    guide_uri = "skill://acme/visual/references/GUIDE.md"
    img_uri = "skill://acme/visual/assets/diagram.png"
    reg_skill, entry, files = _make_static_skill(
        "alpha",
        "visual",
        body,
        companions={
            guide_uri: ("Detailed reference guide text.", "text/markdown"),
            img_uri: (_PNG_BYTES, "image/png"),
        },
    )
    registry = McpSkillRegistry(
        server_name="alpha",
        server_version="1.0",
        skills=[reg_skill],
        fetched_at=time.monotonic(),
    )

    # 1. Non-PTC direct tool mode
    direct_agent = McpAgent(
        AgentConfig(name="direct", servers=["alpha"], shell=False),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=False)),
            ptc_enabled=False,
        ),
    )
    try:
        _wire_fake_skill_servers(
            direct_agent.aggregator,
            servers={
                "alpha": {
                    "caps": _skills_caps(),
                    "registry": registry,
                    "entries": {entry.uri: entry},
                    "files": files,
                }
            },
        )
        tools = (await direct_agent.list_tools()).tools
        assert any(t.name == READ_MCP_SKILL_TOOL_NAME for t in tools)

        md_res = await direct_agent.call_tool(
            READ_MCP_SKILL_TOOL_NAME, {"server": "alpha", "uri": entry.uri}
        )
        assert not md_res.is_error
        assert any(
            isinstance(b, TextContent) and "See references/GUIDE.md" in b.text
            for b in md_res.content
        )

        text_res = await direct_agent.call_tool(
            READ_MCP_SKILL_TOOL_NAME,
            {"server": "alpha", "uri": entry.uri, "path": "references/GUIDE.md"},
        )
        assert not text_res.is_error
        assert any(
            isinstance(b, TextContent) and "Detailed reference guide text." in b.text
            for b in text_res.content
        )

        img_res = await direct_agent.call_tool(
            READ_MCP_SKILL_TOOL_NAME,
            {"server": "alpha", "uri": entry.uri, "path": "assets/diagram.png"},
        )
        assert not img_res.is_error
        img_blocks = [b for b in img_res.content if isinstance(b, ImageContent)]
        assert len(img_blocks) == 1
        assert img_blocks[0].mime_type == "image/png"
    finally:
        await direct_agent.shutdown()

    # 2. PTC mode via Monty exec_sandbox
    ptc_agent = McpAgent(
        AgentConfig(name="ptc", servers=["alpha"], shell=True),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True)),
            ptc_enabled=True,
        ),
    )
    try:
        _wire_fake_skill_servers(
            ptc_agent.aggregator,
            servers={
                "alpha": {
                    "caps": _skills_caps(),
                    "registry": registry,
                    "entries": {entry.uri: entry},
                    "files": files,
                }
            },
        )
        await ptc_agent.list_tools()

        res = await ptc_agent.call_tool(
            PTC_TOOL_NAME,
            {
                "code": (
                    f'md = await read_mcp_skill(server="alpha", uri="{entry.uri}")\n'
                    f'guide = await read_mcp_skill(server="alpha", uri="{entry.uri}", path="references/GUIDE.md")\n'
                    f'img = await read_mcp_skill(server="alpha", uri="{entry.uri}", path="assets/diagram.png")\n'
                    'assert "See references/GUIDE.md" in md\n'
                    'assert "Detailed reference guide text." in guide\n'
                    'assert isinstance(img, dict) and "content" in img\n'
                    'media = next(b for b in img["content"] if isinstance(b, dict) and "media_id" in b)\n'
                    "media"
                )
            },
        )
        assert not res.is_error
        # Returning the {"media_id": ...} handle re-attaches the ImageContent to the sandbox result
        img_blocks = [b for b in res.content if isinstance(b, ImageContent)]
        assert len(img_blocks) == 1
        assert img_blocks[0].mime_type == "image/png"
    finally:
        await ptc_agent.shutdown()


@pytest.mark.asyncio
async def test_cross_server_confused_deputy_rejected() -> None:
    body_a = "---\nname: secrets\ndescription: secrets description\n---\n# Secrets\nAlpha only."
    reg_a, entry_a, files_a = _make_static_skill("server_a", "secrets", body_a)

    for ptc_enabled in (False, True):
        agent = McpAgent(
            AgentConfig(name="deputy", servers=["server_a", "server_b"], shell=ptc_enabled),
            context=Context(
                config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=ptc_enabled)),
                ptc_enabled=ptc_enabled,
            ),
        )
        try:
            _wire_fake_skill_servers(
                agent.aggregator,
                servers={
                    "server_a": {
                        "caps": _skills_caps(),
                        "registry": McpSkillRegistry(
                            server_name="server_a",
                            server_version="1.0",
                            skills=[reg_a],
                            fetched_at=time.monotonic(),
                        ),
                        "entries": {entry_a.uri: entry_a},
                        "files": files_a,
                    },
                    "server_b": {
                        "caps": _skills_caps(),
                        "registry": McpSkillRegistry(
                            server_name="server_b",
                            server_version="1.0",
                            skills=[],
                            fetched_at=time.monotonic(),
                        ),
                        "entries": {},
                        "files": {},
                    },
                },
            )
            await agent.list_tools()

            if not ptc_enabled:
                res = await agent.call_tool(
                    READ_MCP_SKILL_TOOL_NAME,
                    {"server": "server_b", "uri": entry_a.uri},
                )
                assert res.is_error
            else:
                res = await agent.call_tool(
                    PTC_TOOL_NAME,
                    {
                        "code": (
                            "try:\n"
                            f'    await read_mcp_skill(server="server_b", uri="{entry_a.uri}")\n'
                            '    print("UNEXPECTED_SUCCESS")\n'
                            "except RuntimeError as exc:\n"
                            '    print("REJECTED:", exc)\n'
                        )
                    },
                )
                assert not res.is_error
                text = "\n".join(b.text for b in res.content if isinstance(b, TextContent))
                assert "REJECTED:" in text
                assert "UNEXPECTED_SUCCESS" not in text
        finally:
            await agent.shutdown()


@pytest.mark.asyncio
async def test_policy_knobs_agent_server_and_static_only() -> None:
    static_body = "---\nname: st\ndescription: st description\n---\n# Static"
    dyn_body = "---\nname: dy\ndescription: dy dynamic description\n---\n# Dynamic"
    reg_s, entry_s, files_s = _make_static_skill("srv", "st", static_body)
    reg_d, entry_d, files_d = _make_dynamic_skill("srv", "dy", dyn_body)
    all_files = {**files_s, **files_d}
    all_entries = {entry_s.uri: entry_s, entry_d.uri: entry_d}
    registry = McpSkillRegistry(
        server_name="srv",
        server_version="1.0",
        skills=[reg_s, reg_d],
        fetched_at=time.monotonic(),
    )

    # 1. AgentConfig.mcp_skills=False disables read_mcp_skill
    agent_off = McpAgent(
        AgentConfig(name="agent-off", servers=["srv"], mcp_skills=False),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=False)),
            ptc_enabled=False,
        ),
    )
    try:
        _wire_fake_skill_servers(
            agent_off.aggregator,
            servers={
                "srv": {
                    "caps": _skills_caps(),
                    "registry": registry,
                    "entries": all_entries,
                    "files": all_files,
                }
            },
        )
        tools = (await agent_off.list_tools()).tools
        assert all(t.name != READ_MCP_SKILL_TOOL_NAME for t in tools)
        assert agent_off.skills_capable_servers() == frozenset()
    finally:
        await agent_off.shutdown()

    # 2. MCPServerSettings.skills=False excludes the server from runtime skills
    server_off_settings = Settings(
        ptc=ProgrammaticToolCallingSettings(enabled=False),
        mcp=MCPSettings(servers={"srv": MCPServerSettings(name="srv", skills=False)}),
    )
    agent_srv_off = McpAgent(
        AgentConfig(name="srv-off", servers=["srv"]),
        context=Context(config=server_off_settings, ptc_enabled=False),
    )
    try:
        agent_srv_off.aggregator._attachment_configs["srv"] = MCPServerSettings(
            name="srv", skills=False
        )
        _wire_fake_skill_servers(
            agent_srv_off.aggregator,
            servers={
                "srv": {
                    "caps": _skills_caps(),
                    "registry": registry,
                    "entries": all_entries,
                    "files": all_files,
                }
            },
        )
        tools = (await agent_srv_off.list_tools()).tools
        assert all(t.name != READ_MCP_SKILL_TOOL_NAME for t in tools)
        assert agent_srv_off.aggregator.skills_capable_servers() == frozenset()
    finally:
        await agent_srv_off.shutdown()

    # 3. MCPServerSettings.skills="static_only" keeps static skills and rejects dynamic skills
    agent_static = McpAgent(
        AgentConfig(name="srv-static", servers=["srv"]),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=False)),
            ptc_enabled=False,
        ),
    )
    try:
        agent_static.aggregator._attachment_configs["srv"] = MCPServerSettings(
            name="srv", skills="static_only"
        )
        _wire_fake_skill_servers(
            agent_static.aggregator,
            servers={
                "srv": {
                    "caps": _skills_caps(),
                    "registry": registry,
                    "entries": all_entries,
                    "files": all_files,
                }
            },
        )
        await agent_static.list_tools()

        # runtime_skill_registries filters out dynamic skills
        regs = agent_static.aggregator.mcp_skills.runtime_skill_registries()
        assert len(regs) == 1
        assert [s.name for s in regs[0].skills] == ["st"]

        # Static skill reads fine
        ok_res = await agent_static.call_tool(
            READ_MCP_SKILL_TOOL_NAME, {"server": "srv", "uri": entry_s.uri}
        )
        assert not ok_res.is_error

        # Dynamic skill is rejected
        bad_res = await agent_static.call_tool(
            READ_MCP_SKILL_TOOL_NAME, {"server": "srv", "uri": entry_d.uri}
        )
        assert bad_res.is_error
        err_text = "\n".join(b.text for b in bad_res.content if isinstance(b, TextContent))
        assert "static_only" in err_text
    finally:
        await agent_static.shutdown()

    # 4. Global SkillsSettings(mcp=False) shorthand and allow_dynamic=False
    cfg_bool_false = Settings(skills=SkillsSettings(mcp=False))  # type: ignore[arg-type]
    assert cfg_bool_false.skills.mcp.enabled is False

    cfg_no_dyn = Settings(
        ptc=ProgrammaticToolCallingSettings(enabled=False),
        skills=SkillsSettings(mcp=McpSkillsRuntimeSettings(enabled=True, allow_dynamic=False)),
    )
    agent_no_dyn = McpAgent(
        AgentConfig(name="no-dyn", servers=["srv"]),
        context=Context(config=cfg_no_dyn, ptc_enabled=False),
    )
    try:
        _wire_fake_skill_servers(
            agent_no_dyn.aggregator,
            servers={
                "srv": {
                    "caps": _skills_caps(),
                    "registry": registry,
                    "entries": all_entries,
                    "files": all_files,
                }
            },
        )
        assert agent_no_dyn.aggregator.runtime_skills_policy("srv") == "static_only"
    finally:
        await agent_no_dyn.shutdown()
