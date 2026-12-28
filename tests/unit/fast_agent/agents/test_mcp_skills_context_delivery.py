"""Contract tests for `<fastagent:mcp-skills>` context delivery, caching, refresh, and coexistence."""

from __future__ import annotations

import time
from hashlib import sha256
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import (
    ReadResourceResult,
    ResourceListChangedNotification,
    ResourcesCapability,
    ServerCapabilities,
    TextContent,
    TextResourceContents,
    Tool,
)

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.constants import (
    FAST_AGENT_COMPACTION_CHANNEL,
    MCP_SKILLS_FINGERPRINT_META,
    READ_MCP_SKILL_TOOL_NAME,
)
from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.common import get_resource_name, get_server_name
from fast_agent.mcp.mcp_aggregator import MCPAggregator, NamespacedTool
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.skills_extension import SKILLS_EXTENSION, SkillResource
from fast_agent.ptc.catalog import TOOL_SOURCES_FINGERPRINT_META, build_roster
from fast_agent.ptc.context_blocks import (
    is_generated_ptc_context_block,
    user_authored_content,
    user_authored_text,
)
from fast_agent.skills.mcp_prompt import (
    format_mcp_skills_block,
    with_mcp_skills_notice,
)
from fast_agent.skills.mcp_registry import McpRegistrySkill, McpSkillRegistry
from fast_agent.skills.models import McpSkillResource
from fast_agent.skills.provenance import (
    build_mcp_installed_skill_source,
    write_installed_skill_source,
)
from fast_agent.skills.registry import SkillManifest, format_skills_for_prompt

if TYPE_CHECKING:
    from pathlib import Path

pytest.importorskip("pydantic_monty")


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


def _skill(
    server_name: str,
    name: str,
    *,
    uri: str | None = None,
    description: str | None = None,
    dynamic: bool = False,
) -> McpRegistrySkill:
    skill_uri = uri or f"skill://acme/{name}/SKILL.md"
    desc = description if description is not None else f"{name} description"
    body = f"---\nname: {name}\ndescription: {desc}\n---\n# {name}"
    resources: tuple[SkillResource, ...] | str
    if dynamic:
        resources = "dynamic"
    else:
        resources = (
            SkillResource(uri=skill_uri, digest=_digest(body), size=len(body.encode("utf-8"))),
        )
    return McpRegistrySkill(
        name=name,
        description=desc,
        uri=skill_uri,
        frontmatter={"name": name, "description": desc},
        resources=resources,  # type: ignore[arg-type]
        server_name=server_name,
    )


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


def _mcp_skills_blocks(message: PromptMessageExtended) -> list[TextContent]:
    return [
        block
        for block in message.content
        if isinstance(block, TextContent) and MCP_SKILLS_FINGERPRINT_META in (block.meta or {})
    ]


class _CapturingLLM(PassthroughLLM):
    def __init__(self) -> None:
        super().__init__()
        self.seen_turns: list[list[PromptMessageExtended]] = []

    async def _apply_prompt_provider_specific(
        self,
        multipart_messages: list[PromptMessageExtended],
        request_params=None,
        tools=None,
        is_template: bool = False,
    ) -> PromptMessageExtended:
        self.seen_turns.append(list(multipart_messages))
        return await super()._apply_prompt_provider_specific(
            multipart_messages,
            request_params=request_params,
            tools=tools,
            is_template=is_template,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("ptc_enabled", [False, True])
async def test_mcp_skills_delivery_lifecycle_cache_refresh_retract_and_compaction(
    ptc_enabled: bool,
) -> None:
    agent = McpAgent(
        AgentConfig(name="delivery", servers=["hf"], shell=ptc_enabled),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=ptc_enabled)),
            ptc_enabled=ptc_enabled,
        ),
    )
    llm = _CapturingLLM()
    agent._llm = llm

    skill_v1 = _skill("hf", "datasets", description="Query datasets")
    skill_v2 = _skill("hf", "spaces", description="Deploy spaces")
    current_registries: dict[str, McpSkillRegistry] = {
        "hf": McpSkillRegistry(
            server_name="hf",
            server_version="1.0",
            skills=[skill_v1],
            fetched_at=time.monotonic(),
            directory_read=True,
        )
    }
    scan_count = 0

    async def fake_scan(server_name: str, *, cache_mode: str = "use") -> McpSkillRegistry | None:
        nonlocal scan_count
        del cache_mode
        scan_count += 1
        return current_registries.get(server_name)

    try:
        agent.aggregator.initialized = True
        agent.aggregator.server_names = ["hf"]
        agent.aggregator._attached_server_names = ["hf"]
        agent.aggregator._capabilities_cache = {"hf": _skills_caps(directory_read=True)}
        agent.aggregator._mcp_skill_registries = dict(current_registries)
        agent.aggregator._scan_mcp_skill_registry = fake_scan  # type: ignore[method-assign]

        # Turn 1: initial turn injects <fastagent:mcp-skills>
        await agent.generate("hello turn 1")
        turn1_msg = llm.seen_turns[-1][-1]
        turn1_blocks = _mcp_skills_blocks(turn1_msg)
        assert len(turn1_blocks) == 1
        assert "<fastagent:mcp-skills>" in turn1_blocks[0].text
        assert 'name="datasets"' in turn1_blocks[0].text
        assert 'directory_read="true"' in turn1_blocks[0].text
        assert scan_count == 0

        # Turn 2: unchanged catalog -> omitted (preserves KV prompt cache)
        await agent.generate("hello turn 2")
        turn2_msg = llm.seen_turns[-1][-1]
        assert _mcp_skills_blocks(turn2_msg) == []
        assert scan_count == 0

        # ResourceListChangedNotification marks server stale; next turn refreshes lazily
        current_registries["hf"] = McpSkillRegistry(
            server_name="hf",
            server_version="1.0",
            skills=[skill_v1, skill_v2],
            fetched_at=time.monotonic(),
            directory_read=True,
        )
        callback_runtime = MCPClientCallbackRuntime(
            server_name="hf",
            server_config=None,
            aggregator=agent.aggregator,
        )
        await callback_runtime._handle_message(ResourceListChangedNotification())
        assert scan_count == 0  # lazy: no eager storm on notification

        # Turn 3: refreshes via skills/list and re-emits updated snapshot
        await agent.generate("hello turn 3")
        turn3_msg = llm.seen_turns[-1][-1]
        turn3_blocks = _mcp_skills_blocks(turn3_msg)
        assert scan_count == 1
        assert len(turn3_blocks) == 1
        assert 'name="spaces"' in turn3_blocks[0].text

        # Simulate compaction checkpoint -> next turn re-injects current catalog
        agent.message_history.append(
            PromptMessageExtended(
                role="assistant",
                content=[TextContent(type="text", text="Compacted summary.")],
                channels={
                    FAST_AGENT_COMPACTION_CHANNEL: [TextContent(type="text", text="compacted")]
                },
            )
        )
        await agent.generate("hello after compaction")
        turn4_msg = llm.seen_turns[-1][-1]
        turn4_blocks = _mcp_skills_blocks(turn4_msg)
        assert len(turn4_blocks) == 1
        assert 'name="spaces"' in turn4_blocks[0].text

        # Disconnect last skills server -> emits one retraction block, then stays silent
        agent.aggregator.server_names = []
        agent.aggregator._attached_server_names = []
        agent.aggregator._capabilities_cache = {}
        agent.aggregator._mcp_skill_registries = {}
        agent.aggregator.mcp_skills.clear_server("hf")

        await agent.generate("hello after disconnect")
        turn5_msg = llm.seen_turns[-1][-1]
        turn5_blocks = _mcp_skills_blocks(turn5_msg)
        assert len(turn5_blocks) == 1
        assert (turn5_blocks[0].meta or {})[MCP_SKILLS_FINGERPRINT_META] == "empty"
        assert "No MCP-served skills are currently available" in turn5_blocks[0].text

        await agent.generate("hello still disconnected")
        turn6_msg = llm.seen_turns[-1][-1]
        assert _mcp_skills_blocks(turn6_msg) == []
    finally:
        await agent.shutdown()


def test_user_authored_content_and_text_strip_mcp_skills_block() -> None:
    registry = McpSkillRegistry(
        server_name="hf",
        server_version="1.0",
        skills=[_skill("hf", "datasets")],
        fetched_at=time.monotonic(),
    )
    user_msg = PromptMessageExtended(
        role="user",
        content=[TextContent(type="text", text="Summarize the dataset.")],
    )
    updated = with_mcp_skills_notice(
        [user_msg],
        None,
        history=[],
        registries=[registry],
    )
    assert len(updated[-1].content) == 2
    generated_block = updated[-1].content[1]
    assert is_generated_ptc_context_block(generated_block)
    assert len(user_authored_content(updated[-1].content)) == 1
    assert user_authored_text(updated[-1].content) == "Summarize the dataset."


def test_coexistence_prefix_disambiguation_local_copy_escaping_and_budget(tmp_path: Path) -> None:
    # 1. Local skill with same name ("datasets") and MCP sidecar provenance
    local_dir = tmp_path / "datasets"
    local_dir.mkdir()
    local_md = local_dir / "SKILL.md"
    local_md.write_text(
        "---\nname: datasets\ndescription: Local datasets\n---\n# Local", encoding="utf-8"
    )
    write_installed_skill_source(
        local_dir,
        build_mcp_installed_skill_source(
            server_name="hf",
            server_version="1.0",
            skill_uri="skill://acme/datasets/SKILL.md",
            fingerprint="sha256:abc",
            resources=(
                McpSkillResource(
                    uri="skill://acme/datasets/SKILL.md", digest="sha256:abc", size=10
                ),
            ),
            revision="sha256:rev",
        ),
    )
    local_manifest = SkillManifest(
        name="datasets",
        description="Local datasets",
        body="# Local",
        path=local_md,
    )

    # Local <available_skills> wording is scoped to local filesystem skills
    local_prompt = format_skills_for_prompt([local_manifest])
    assert (
        "For local filesystem skills, only use Skills listed in <available_skills> below."
        in local_prompt
    )
    assert "\nOnly use Skills listed in <available_skills> below." not in local_prompt

    # 2. MCP registries: same-name collision with local skill, same-server duplicate names,
    #    XML escaping, control chars in server display name, >240-char description, 0-skill server
    long_desc = "word " * 80
    reg_hf = McpSkillRegistry(
        server_name="hf",
        server_version="1.0",
        skills=[
            _skill("hf", "datasets", uri="skill://acme/datasets/SKILL.md", description=long_desc),
        ],
        directory_read=True,
    )
    reg_acme = McpSkillRegistry(
        server_name="acme",
        server_version="1.0",
        skills=[
            _skill(
                "acme",
                "refunds",
                uri="skill://acme/billing/refunds/SKILL.md",
                description='Handle <billing> & "invoice" refunds.',
            ),
            _skill(
                "acme",
                "refunds",
                uri="skill://acme/support/refunds/SKILL.md",
                description="Draft support replies.",
            ),
        ],
        directory_read=False,
    )
    reg_empty = McpSkillRegistry(
        server_name="pointer_only",
        server_version="1.0",
        skills=[],
        directory_read=False,
    )

    formatted = format_mcp_skills_block(
        [reg_hf, reg_acme, reg_empty],
        server_display_names={"hf": "hf\n\x00srv", "acme": "acme", "pointer_only": "pointer_only"},
        local_manifests=[local_manifest],
    )
    assert formatted is not None
    _fp, xml = formatted

    # Sanitized server name (no newline or NUL)
    assert 'name="hf srv"' in xml
    # Local copy provenance tag
    assert 'local_copy="installed"' in xml
    # Same-server duplicate skill names disambiguated via minimal trailing URI segment
    assert 'name="refunds" prefix="billing" uri="skill://acme/billing/refunds/SKILL.md"' in xml
    assert 'name="refunds" prefix="support" uri="skill://acme/support/refunds/SKILL.md"' in xml
    # XML escaping in description
    assert "Handle &lt;billing&gt; &amp;" in xml
    # Long description trimmed with ellipsis
    assert "…" in xml
    # 0-skill server still announced for skills/get pointers
    assert 'name="pointer_only"' in xml
    assert "skills/list" in xml

    # 3. Per-server cap emits <omitted> pointer
    many = McpSkillRegistry(
        server_name="many",
        server_version="1.0",
        skills=[_skill("many", f"s{i}", uri=f"skill://many/s{i}/SKILL.md") for i in range(5)],
    )
    capped = format_mcp_skills_block([many], max_per_server=2)
    assert capped is not None
    assert '<omitted count="3">' in capped[1]
    assert 'read_mcp_skill(server="many", action="list_skills")' in capped[1]


@pytest.mark.asyncio
async def test_zero_tool_skill_only_server_in_ptc_tool_sources_roster(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fast_agent.ptc.runtime.PTC_SEARCH_EXTRA_BYTE_THRESHOLD", 10_000)

    # Unit check on build_roster directly
    roster = build_roster(
        sources={"big_op_0": "big"},
        deferred={"big_op_0"},
        unavailable={"skills_only": "no functions loaded"},
        skills_sources={"skills_only"},
    )
    rendered = roster.render()
    assert (
        "- skills_only: 0 functions (no functions loaded; supports skills — see "
        '<fastagent:mcp-skills> or read_mcp_skill(server="skills_only", ...))' in rendered
    )

    # End-to-end McpAgent check: <fastagent:tool-sources> includes the 0-tool skills server note
    agent = McpAgent(
        AgentConfig(name="roster-agent", servers=["skills_only", "big"], shell=True),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True)),
            ptc_enabled=True,
            ptc_search_forced=True,
        ),
    )
    llm = _CapturingLLM()
    agent._llm = llm
    try:
        agent.aggregator.initialized = True
        agent.aggregator.server_names = ["skills_only", "big"]
        agent.aggregator._attached_server_names = ["skills_only", "big"]
        agent.aggregator._capabilities_cache = {
            "skills_only": _skills_caps(),
            "big": ServerCapabilities(),
        }
        agent.aggregator._mcp_skill_registries = {
            "skills_only": McpSkillRegistry(
                server_name="skills_only",
                server_version="1.0",
                skills=[_skill("skills_only", "guide")],
                fetched_at=time.monotonic(),
            )
        }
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

        await agent.generate("check roster")
        turn_msg = llm.seen_turns[-1][-1]
        tool_sources_blocks = [
            b
            for b in turn_msg.content
            if isinstance(b, TextContent) and TOOL_SOURCES_FINGERPRINT_META in (b.meta or {})
        ]
        assert len(tool_sources_blocks) == 1
        assert "supports skills — see <fastagent:mcp-skills>" in tool_sources_blocks[0].text
        assert 'read_mcp_skill(server="skills_only", ...)' in tool_sources_blocks[0].text
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_clear_resets_active_mcp_skill_windows() -> None:
    body = "---\nname: guide\ndescription: guide description\n---\n# Guide"
    uri = "skill://acme/guide/SKILL.md"
    res_item = SkillResource(uri=uri, digest=_digest(body), size=len(body.encode("utf-8")))
    reg_skill = McpRegistrySkill(
        name="guide",
        description="guide description",
        uri=uri,
        frontmatter={"name": "guide", "description": "guide description"},
        resources=(res_item,),
        server_name="alpha",
    )

    agent = McpAgent(
        AgentConfig(name="clear-test", servers=["alpha"], shell=False),
        context=Context(
            config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=False)),
            ptc_enabled=False,
        ),
    )
    try:
        agent.aggregator.initialized = True
        agent.aggregator.server_names = ["alpha"]
        agent.aggregator._attached_server_names = ["alpha"]
        agent.aggregator._capabilities_cache = {"alpha": _skills_caps()}
        agent.aggregator._mcp_skill_registries = {
            "alpha": McpSkillRegistry(
                server_name="alpha",
                server_version="1.0",
                skills=[reg_skill],
                fetched_at=time.monotonic(),
            )
        }

        async def fake_get_resource(
            resource_uri: str,
            server_name: str | None = None,
            *,
            cache_mode: str = "use",
        ) -> ReadResourceResult:
            del server_name, cache_mode
            return ReadResourceResult(
                contents=[
                    TextResourceContents(uri=resource_uri, text=body, mime_type="text/markdown")
                ]
            )

        agent.aggregator.get_resource = fake_get_resource  # type: ignore[method-assign]
        await agent.list_tools()

        res = await agent.call_tool(READ_MCP_SKILL_TOOL_NAME, {"server": "alpha", "uri": uri})
        assert not res.is_error
        assert len(agent.aggregator.mcp_skills.active_mcp_skills()) == 1

        agent.clear()
        assert agent.aggregator.mcp_skills.active_mcp_skills() == ()
    finally:
        await agent.shutdown()


def test_format_mcp_skills_block_order_independent_fingerprint() -> None:
    s_a = _skill("srv", "alpha", uri="skill://acme/alpha/SKILL.md", description="Alpha skill")
    s_b = _skill("srv", "beta", uri="skill://acme/beta/SKILL.md", description="Beta skill")
    reg_ab = McpSkillRegistry(server_name="srv", server_version="1.0", skills=[s_a, s_b])
    reg_ba = McpSkillRegistry(server_name="srv", server_version="1.0", skills=[s_b, s_a])

    res_ab = format_mcp_skills_block([reg_ab])
    res_ba = format_mcp_skills_block([reg_ba])
    assert res_ab is not None
    assert res_ba is not None
    fp_ab, xml_ab = res_ab
    fp_ba, xml_ba = res_ba
    assert fp_ab == fp_ba
    assert xml_ab == xml_ba
