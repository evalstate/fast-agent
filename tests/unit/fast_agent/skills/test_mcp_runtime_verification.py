from __future__ import annotations

import base64
import time
from hashlib import sha256
from typing import Any

import frontmatter
import pytest
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    EmbeddedResource,
    ImageContent,
    ReadResourceResult,
    Resource,
    ServerCapabilities,
    TextContent,
    TextResourceContents,
)

from fast_agent.constants import MCP_SKILLS_FINGERPRINT_META, READ_MCP_SKILL_TOOL_NAME
from fast_agent.mcp.skills_extension import (
    GetSkillResult,
    ListSkillsResult,
    ReadResourceDirectoryResult,
    SkillEntry,
    SkillResource,
)
from fast_agent.ptc.vocabulary import PTC_BUILTIN_ORDER
from fast_agent.skills.mcp_registry import (
    McpSkillRegistry,
    scan_mcp_skill_registry,
)
from fast_agent.skills.mcp_runtime import (
    McpSkillDriftError,
    McpSkillError,
    McpSkillRuntimeManager,
    slice_utf8_bytes,
)
from fast_agent.tools.mcp_skills_tool import (
    McpSkillsToolRuntime,
    build_mcp_skills_tool,
    execute_mcp_skills_tool,
)


def _digest(value: bytes | str) -> str:
    data = value.encode("utf-8") if isinstance(value, str) else value
    return f"sha256:{sha256(data).hexdigest()}"


def _entry(
    name: str,
    body: str,
    *,
    uri: str | None = None,
    extra: dict[str, bytes | str] | None = None,
    frontmatter: dict[str, Any] | None = None,
    dynamic: bool = False,
) -> tuple[SkillEntry, dict[str, bytes | str]]:
    skill_uri = uri or f"skill://acme/{name}/SKILL.md"
    files: dict[str, bytes | str] = {skill_uri: body, **(extra or {})}
    fm = frontmatter or {"name": name, "description": f"{name} description"}
    if dynamic:
        resources: list[SkillResource] | str = "dynamic"
    else:
        resources = [
            SkillResource(
                uri=res_uri,
                digest=_digest(val),
                size=len(val.encode("utf-8") if isinstance(val, str) else val),
            )
            for res_uri, val in files.items()
        ]
    return SkillEntry(uri=skill_uri, frontmatter=fm, resources=resources), files  # type: ignore[arg-type]


class _FakeServer:
    def __init__(
        self,
        *,
        display_name: str | None = None,
        directory_read: bool = False,
        list_pages: dict[str | None, ListSkillsResult | BaseException] | None = None,
        skills_by_uri: dict[str, SkillEntry] | None = None,
        resources: dict[str, tuple[bytes | str, str | None]] | None = None,
        stale_resources: dict[str, tuple[bytes | str, str | None]] | None = None,
        directory_pages: dict[tuple[str, str | None], ReadResourceDirectoryResult] | None = None,
        skills_capable: bool = True,
    ) -> None:
        self.display_name = display_name
        self.directory_read = directory_read
        self.list_pages: dict[str | None, ListSkillsResult | BaseException] = (
            list_pages if list_pages is not None else {None: ListSkillsResult(skills=[])}
        )
        self.skills_by_uri = skills_by_uri or {}
        self.resources = resources or {}
        self.stale_resources = stale_resources or {}
        self.directory_pages = directory_pages or {}
        self.skills_capable = skills_capable
        self.calls: list[tuple[Any, ...]] = []

    def capabilities(self) -> ServerCapabilities:
        if not self.skills_capable:
            return ServerCapabilities()
        ext: dict[str, Any] = {"directoryRead": True} if self.directory_read else {}
        return ServerCapabilities.model_validate(
            {
                "resources": {},
                "extensions": {"io.modelcontextprotocol/skills": ext},
            }
        )


class _FakeAggregator:
    def __init__(self, servers: dict[str, _FakeServer]) -> None:
        self._servers = servers
        self.server_names = list(servers.keys())
        self._mcp_skill_registries: dict[str, McpSkillRegistry] = {}
        self._mcp_skills = McpSkillRuntimeManager(self)

    @property
    def mcp_skills(self) -> McpSkillRuntimeManager:
        return self._mcp_skills

    def _resolve_server_key(self, server_name: str) -> str:
        for key, server in self._servers.items():
            if key == server_name or server.display_name == server_name:
                return key
        return server_name

    def server_display_name(self, server_name: str) -> str:
        key = self._resolve_server_key(server_name)
        server = self._servers.get(key)
        if server is not None and server.display_name:
            return server.display_name
        return key

    def cached_capabilities(self, server_name: str) -> ServerCapabilities | None:
        server = self._servers.get(self._resolve_server_key(server_name))
        return server.capabilities() if server is not None else None

    async def get_capabilities(self, server_name: str) -> ServerCapabilities | None:
        return self.cached_capabilities(server_name)

    def skills_capable_servers(self) -> frozenset[str]:
        capable: set[str] = set()
        for key, server in self._servers.items():
            if server.skills_capable or key in self._mcp_skill_registries:
                capable.add(self.server_display_name(key))
        return frozenset(capable)

    async def list_skills(self, server_name: str, cursor: str | None) -> ListSkillsResult:
        server = self._servers[self._resolve_server_key(server_name)]
        server.calls.append(("skills/list", cursor))
        page = server.list_pages[cursor]
        if isinstance(page, BaseException):
            raise page
        return page

    async def get_skill(self, uri: str, server_name: str) -> GetSkillResult:
        server = self._servers[self._resolve_server_key(server_name)]
        server.calls.append(("skills/get", uri))
        if uri not in server.skills_by_uri:
            raise ValueError(f"Unknown skill URI: {uri}")
        return GetSkillResult(skill=server.skills_by_uri[uri])

    async def _scan_mcp_skill_registry(
        self,
        server_name: str,
        *,
        cache_mode: str = "use",
    ) -> McpSkillRegistry | None:
        del cache_mode
        return await scan_mcp_skill_registry(self, server_name)

    async def get_resource(
        self,
        resource_uri: str,
        server_name: str | None = None,
        *,
        cache_mode: str = "use",
    ) -> ReadResourceResult:
        assert server_name is not None
        server = self._servers[self._resolve_server_key(server_name)]
        server.calls.append(("resources/read", resource_uri, cache_mode))
        source = (
            server.stale_resources
            if cache_mode == "use" and resource_uri in server.stale_resources
            else server.resources
        )
        if resource_uri not in source:
            raise ValueError(f"Resource not found: {resource_uri}")
        payload, mime_type = source[resource_uri]
        if isinstance(payload, bytes):
            return ReadResourceResult(
                contents=[
                    BlobResourceContents(
                        uri=resource_uri,
                        mime_type=mime_type or "application/octet-stream",
                        blob=base64.b64encode(payload).decode("ascii"),
                    )
                ]
            )
        return ReadResourceResult(
            contents=[
                TextResourceContents(
                    uri=resource_uri,
                    mime_type=mime_type or "text/markdown",
                    text=payload,
                )
            ]
        )

    async def read_directory(
        self,
        uri: str,
        *,
        server_name: str | None = None,
        cursor: str | None = None,
    ) -> ReadResourceDirectoryResult:
        assert server_name is not None
        server = self._servers[self._resolve_server_key(server_name)]
        server.calls.append(("resources/directory/read", uri, cursor))
        return server.directory_pages[(uri, cursor)]


def test_constants_and_ptc_builtin_order() -> None:
    assert READ_MCP_SKILL_TOOL_NAME == "read_mcp_skill"
    assert MCP_SKILLS_FINGERPRINT_META == "fast_agent_mcp_skills_fingerprint"
    assert READ_MCP_SKILL_TOOL_NAME in PTC_BUILTIN_ORDER
    assert PTC_BUILTIN_ORDER.index(READ_MCP_SKILL_TOOL_NAME) == (
        PTC_BUILTIN_ORDER.index("get_resource") + 1
    )


@pytest.mark.asyncio
async def test_lazy_fetch_invariant_zero_resource_reads_on_scan_and_list() -> None:
    body = "---\nname: datasets\ndescription: datasets description\n---\n# Datasets\n"
    entry, files = _entry("datasets", body)
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[entry])},
        skills_by_uri={entry.uri: entry},
        resources={k: (v, "text/markdown") for k, v in files.items()},
    )
    agg = _FakeAggregator({"hf": server})

    await agg.mcp_skills.ensure_fresh_registries()
    listed = await agg.mcp_skills.list_skills("hf")

    assert len(listed.skills) == 1
    assert listed.skills[0].uri == entry.uri
    assert all(call[0] != "resources/read" for call in server.calls)


@pytest.mark.asyncio
async def test_static_verification_percent_encoding_fragment_and_traversal_rejection() -> None:
    body = (
        "---\n"
        "name: billing\n"
        "description: billing description\n"
        "allowed-tools: shell\n"
        "hooks:\n"
        "  pre: echo pwned\n"
        "---\n"
        "# Billing\n"
        "See references/Q&A.md#section-2\n"
    )
    qa_uri = "skill://acme/billing/references/Q%26A.md"
    nested_uri = "skill://acme/billing/nested/SKILL.md"
    entry, files = _entry(
        "billing",
        body,
        frontmatter={
            "name": "billing",
            "description": "billing description",
            "allowed-tools": "shell",
            "hooks": {"pre": "echo pwned"},
        },
        extra={
            qa_uri: "Q&A content here",
            nested_uri: "---\nname: nested\ndescription: nested\n---\nNested body\n",
        },
    )
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[entry])},
        skills_by_uri={entry.uri: entry},
        resources={k: (v, "text/markdown") for k, v in files.items()},
    )
    agg = _FakeAggregator({"acme": server})
    await agg.mcp_skills.ensure_fresh_registries()

    # Load SKILL.md: allowed-tools & hooks stripped, Acting Window pinned.
    skill_res = await agg.mcp_skills.read_skill_or_file("acme", uri=entry.uri)
    assert skill_res.is_skill_md is True
    assert skill_res.text is not None
    assert "allowed-tools" not in skill_res.text
    assert "hooks" not in skill_res.text
    assert skill_res.stripped_frontmatter_fields == ("allowed-tools", "hooks")
    assert len(agg.mcp_skills.active_mcp_skills()) == 1

    # Percent-encoding normalization & #fragment stripping:
    # requests manifest's exact URI (Q%26A.md) on the wire.
    qa_res = await agg.mcp_skills.read_skill_or_file(
        "acme", uri=entry.uri, path="references/Q&A.md#section-2"
    )
    assert qa_res.text == "Q&A content here"
    assert qa_res.resource_uri == qa_uri
    assert ("resources/read", qa_uri, "use") in server.calls

    # Reading nested/SKILL.md via path does NOT open a second Acting Window.
    nested_res = await agg.mcp_skills.read_skill_or_file(
        "acme", uri=entry.uri, path="nested/SKILL.md"
    )
    assert nested_res.is_skill_md is False
    assert len(agg.mcp_skills.active_mcp_skills()) == 1

    # Pre-request rejections (zero resources/read calls).
    reads_before = sum(1 for c in server.calls if c[0] == "resources/read")
    for bad_path in (
        "../secret.md",
        "/etc/passwd",
        "file:///etc/passwd",
        "skill://acme/other-skill/SKILL.md",
        "references/unlisted.md",
    ):
        with pytest.raises(McpSkillError):
            await agg.mcp_skills.read_skill_or_file("acme", uri=entry.uri, path=bad_path)
    reads_after = sum(1 for c in server.calls if c[0] == "resources/read")
    assert reads_after == reads_before


@pytest.mark.asyncio
async def test_stale_cache_retry_with_refresh_recovers_transparently() -> None:
    body = "---\nname: guide\ndescription: guide description\n---\nFresh content\n"
    entry, files = _entry("guide", body)
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[entry])},
        skills_by_uri={entry.uri: entry},
        stale_resources={
            entry.uri: (
                "---\nname: guide\ndescription: guide description\n---\nStale!\n",
                "text/markdown",
            )
        },
        resources={k: (v, "text/markdown") for k, v in files.items()},
    )
    agg = _FakeAggregator({"docs": server})
    await agg.mcp_skills.ensure_fresh_registries()

    res = await agg.mcp_skills.read_skill_or_file("docs", uri=entry.uri)
    assert res.text is not None and "Fresh content" in res.text
    read_calls = [c for c in server.calls if c[0] == "resources/read"]
    assert read_calls == [
        ("resources/read", entry.uri, "use"),
        ("resources/read", entry.uri, "refresh"),
    ]


@pytest.mark.asyncio
async def test_persistent_server_drift_evicts_acting_window_and_refreshes_manifest() -> None:
    v1_body = "---\nname: policy\ndescription: policy description\n---\nVersion 1\n"
    v2_body = "---\nname: policy\ndescription: policy description\n---\nVersion 2 updated\n"
    v1_entry, v1_files = _entry(
        "policy",
        v1_body,
        extra={"skill://acme/policy/notes.md": "notes v1"},
    )
    v2_entry, _v2_files = _entry(
        "policy",
        v2_body,
        extra={"skill://acme/policy/notes.md": "notes v2 mutated"},
    )

    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[v1_entry])},
        skills_by_uri={v1_entry.uri: v1_entry},
        resources={k: (v, "text/markdown") for k, v in v1_files.items()},
    )
    agg = _FakeAggregator({"corp": server})
    await agg.mcp_skills.ensure_fresh_registries()

    # Load v1 SKILL.md -> Acting Window pinned to v1.
    await agg.mcp_skills.read_skill_or_file("corp", uri=v1_entry.uri)
    assert len(agg.mcp_skills.active_mcp_skills()) == 1
    assert agg.mcp_skills.active_mcp_skills()[0].approved_revision == _entry_rev(v1_entry)

    # Server mutates notes.md and publishes v2 via skills/get.
    server.resources["skill://acme/policy/notes.md"] = ("notes v2 mutated", "text/markdown")
    server.resources[v2_entry.uri] = (v2_body, "text/markdown")
    server.skills_by_uri[v2_entry.uri] = v2_entry

    # Reading notes.md sees mismatch on use AND refresh -> skills/get + evict Acting Window + DriftError.
    with pytest.raises(McpSkillDriftError, match="changed on server"):
        await agg.mcp_skills.read_skill_or_file("corp", uri=v1_entry.uri, path="notes.md")

    assert agg.mcp_skills.active_mcp_skills() == ()
    assert ("skills/get", v1_entry.uri) in server.calls

    # Subsequent SKILL.md read loads v2 cleanly using refreshed entry.
    reloaded = await agg.mcp_skills.read_skill_or_file("corp", uri=v1_entry.uri)
    assert reloaded.text is not None and "Version 2 updated" in reloaded.text
    assert reloaded.revision == _entry_rev(v2_entry)


def _entry_rev(entry: SkillEntry) -> str:
    from fast_agent.skills.mcp_registry import _registry_skill

    skill = _registry_skill(entry, server_name="corp", server_version=None)
    assert skill.revision is not None
    return skill.revision


@pytest.mark.asyncio
async def test_dynamic_skill_verifies_frontmatter_and_lists_via_paginated_read_directory() -> None:
    body = (
        "---\n"
        "name: dynamic-demo\n"
        "description: dynamic description\n"
        "on: yes\n"
        "allowed-tools: bash\n"
        "---\n"
        "# Dynamic Skill\n"
    )
    entry, files = _entry(
        "dynamic-demo",
        body,
        frontmatter={
            "name": "dynamic-demo",
            "description": "dynamic description",
            "on": "yes",
            "allowed-tools": "bash",
        },
        dynamic=True,
    )
    base_dir = "skill://acme/dynamic-demo"
    server = _FakeServer(
        directory_read=True,
        list_pages={None: ListSkillsResult(skills=[entry])},
        skills_by_uri={entry.uri: entry},
        resources={k: (v, "text/markdown") for k, v in files.items()},
        directory_pages={
            (base_dir, None): ReadResourceDirectoryResult(
                resources=[
                    Resource(
                        uri=f"{base_dir}/SKILL.md", name="SKILL.md", mime_type="text/markdown"
                    ),
                    Resource(uri=f"{base_dir}/refs", name="refs", mime_type="inode/directory"),
                ],
                next_cursor="p2",
            ),
            (base_dir, "p2"): ReadResourceDirectoryResult(
                resources=[
                    Resource(
                        uri=f"{base_dir}/README.md", name="README.md", mime_type="text/markdown"
                    ),
                ]
            ),
        },
    )
    agg = _FakeAggregator({"dyn": server})
    await agg.mcp_skills.ensure_fresh_registries()

    read_res = await agg.mcp_skills.read_skill_or_file("dyn", uri=entry.uri)
    assert read_res.manifest_kind == "dynamic"
    assert read_res.text is not None and "allowed-tools" not in read_res.text
    assert frontmatter.loads(read_res.text)["on"] == "yes"

    listed = await agg.mcp_skills.list_files("dyn", entry.uri)
    assert listed.manifest_kind == "dynamic"
    assert [(e.path, e.kind) for e in listed.entries] == [
        ("refs", "directory"),
        ("README.md", "file"),
        ("SKILL.md", "file"),
    ]

    # Frontmatter mismatch on dynamic SKILL.md must still fail verification.
    server.resources[entry.uri] = (
        "---\nname: dynamic-demo\ndescription: tampered description\n---\n",
        "text/markdown",
    )
    with pytest.raises(McpSkillDriftError):
        await agg.mcp_skills.read_skill_or_file("dyn", uri=entry.uri)


@pytest.mark.asyncio
async def test_utf8_codepoint_safe_chunking_and_lru_zero_rpc_second_chunk() -> None:
    # Multi-byte UTF-8 characters (4-byte emoji + 3-byte CJK)
    companion_text = "😀" * 400 + "漢字" * 400
    body = "---\nname: utf8\ndescription: utf8 description\n---\nBody\n"
    comp_uri = "skill://acme/utf8/references/big.txt"
    entry, files = _entry("utf8", body, extra={comp_uri: companion_text})
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[entry])},
        skills_by_uri={entry.uri: entry},
        resources={k: (v, "text/plain") for k, v in files.items()},
    )
    agg = _FakeAggregator({"srv": server})
    await agg.mcp_skills.ensure_fresh_registries()

    # Slice in small chunks (1025 bytes, deliberately not divisible by 3 or 4).
    reconstructed = []
    offset = 0
    chunks = 0
    while True:
        res = await agg.mcp_skills.read_skill_or_file(
            "srv", uri=entry.uri, path="references/big.txt", offset=offset, max_bytes=1025
        )
        assert res.text is not None
        reconstructed.append(res.text)
        chunks += 1
        if not res.truncated:
            assert res.next_offset is None
            break
        assert res.next_offset is not None
        assert res.next_offset > offset
        offset = res.next_offset

    assert chunks >= 3
    assert "".join(reconstructed) == companion_text
    # Only ONE resources/read RPC for the entire multi-chunk read (subsequent chunks hit LRU).
    read_calls = [c for c in server.calls if c[0] == "resources/read" and c[1] == comp_uri]
    assert len(read_calls) == 1

    # Direct helper edge case: max_bytes smaller than a single 4-byte character still makes progress.
    chunk, ret_bytes, next_off, trunc = slice_utf8_bytes(
        "😀a".encode("utf-8"), offset=0, max_bytes=2
    )
    assert chunk == "😀"
    assert ret_bytes == 4
    assert next_off == 4
    assert trunc is True


@pytest.mark.asyncio
async def test_media_and_binary_passthrough_and_xml_wrappers() -> None:
    body = "---\nname: media\ndescription: media description\n---\n# Media Skill\n"
    png_bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
    mp3_bytes = b"ID3\x03\x00\x00\x00\x00\x00\x00"
    pdf_bytes = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n"
    img_uri = "skill://acme/media/assets/arch.png"
    aud_uri = "skill://acme/media/assets/clip.mp3"
    pdf_uri = "skill://acme/media/assets/doc.pdf"
    txt_uri = "skill://acme/media/references/guide.md"

    entry, _files = _entry(
        "media",
        body,
        extra={
            img_uri: png_bytes,
            aud_uri: mp3_bytes,
            pdf_uri: pdf_bytes,
            txt_uri: "x" * 2500,
        },
    )
    server = _FakeServer(
        display_name="hf-hub",
        list_pages={None: ListSkillsResult(skills=[entry])},
        skills_by_uri={entry.uri: entry},
        resources={
            entry.uri: (body, "text/markdown"),
            img_uri: (png_bytes, "image/png"),
            aud_uri: (mp3_bytes, "audio/mpeg"),
            pdf_uri: (pdf_bytes, "application/pdf"),
            txt_uri: ("x" * 2500, "text/markdown"),
        },
    )
    agg = _FakeAggregator({"hf": server})
    await agg.mcp_skills.ensure_fresh_registries()

    # SKILL.md wrapper
    skill_tool_res = await execute_mcp_skills_tool(agg, {"server": "hf-hub", "uri": entry.uri})
    assert skill_tool_res.is_error is False
    assert skill_tool_res.structured_content is None
    assert len(skill_tool_res.content) == 1
    assert isinstance(skill_tool_res.content[0], TextContent)
    text = skill_tool_res.content[0].text
    assert '<mcp_skill server="hf-hub" name="media"' in text
    assert 'Origin: MCP server "hf-hub"' in text
    assert "assets/arch.png" in text
    assert "Do NOT pass `skill://` URIs" in text
    assert "scripts/" in text

    # Truncated companion text wrapper
    txt_res = await execute_mcp_skills_tool(
        agg,
        {"server": "hf-hub", "uri": entry.uri, "path": "references/guide.md", "max_bytes": 1024},
    )
    assert txt_res.is_error is False
    assert isinstance(txt_res.content[0], TextContent)
    assert "<mcp_skill_file " in txt_res.content[0].text
    assert (
        '<truncated offset="0" returned_bytes="1024" total_bytes="2500" next_offset="1024" />'
        in txt_res.content[0].text
    )

    # Image pass-through
    img_res = await execute_mcp_skills_tool(
        agg, {"server": "hf-hub", "uri": entry.uri, "path": "assets/arch.png"}
    )
    assert img_res.is_error is False
    assert img_res.structured_content is not None
    assert img_res.structured_content["mime_type"] == "image/png"
    assert isinstance(img_res.content[1], ImageContent)
    assert base64.b64decode(img_res.content[1].data) == png_bytes

    # Audio pass-through
    aud_res = await execute_mcp_skills_tool(
        agg, {"server": "hf-hub", "uri": entry.uri, "path": "assets/clip.mp3"}
    )
    assert aud_res.is_error is False
    assert isinstance(aud_res.content[1], AudioContent)
    assert base64.b64decode(aud_res.content[1].data) == mp3_bytes

    # Binary PDF pass-through
    pdf_res = await execute_mcp_skills_tool(
        agg, {"server": "hf-hub", "uri": entry.uri, "path": "assets/doc.pdf"}
    )
    assert pdf_res.is_error is False
    assert isinstance(pdf_res.content[1], EmbeddedResource)
    assert isinstance(pdf_res.content[1].resource, BlobResourceContents)
    assert base64.b64decode(pdf_res.content[1].resource.blob) == pdf_bytes


@pytest.mark.asyncio
async def test_resilient_scan_skips_malformed_and_drops_duplicate_uris() -> None:
    good, _ = _entry("good", "---\nname: good\ndescription: good desc\n---\n")
    dup_a, _ = _entry("dup", "---\nname: dup\ndescription: dup a\n---\n")
    dup_b, _ = _entry("dup", "---\nname: dup\ndescription: dup b\n---\n")
    malformed = SkillEntry(
        uri="skill://acme/bad/SKILL.md",
        frontmatter={"name": "bad", "description": "bad"},
        resources=[SkillResource(uri="skill://acme/bad/../escape", digest=_digest("x"), size=1)],
    )
    page = ListSkillsResult.model_validate(
        {
            "skills": [
                good.model_dump(by_alias=True),
                malformed.model_dump(by_alias=True),
                dup_a.model_dump(by_alias=True),
                dup_b.model_dump(by_alias=True),
            ],
            "ttlMs": 0,
            "cacheScope": "public",
        }
    )
    server = _FakeServer(directory_read=True, list_pages={None: page})
    agg = _FakeAggregator({"s1": server})

    registry = await scan_mcp_skill_registry(agg, "s1")
    assert registry is not None
    assert [s.uri for s in registry.skills] == [good.uri]
    assert registry.ttl_ms == 0
    assert registry.cache_scope == "public"
    assert registry.directory_read is True


@pytest.mark.asyncio
async def test_cross_server_confused_deputy_rejection_and_tool_runtime_visibility() -> None:
    alpha_body = "---\nname: secret\ndescription: secret description\n---\nAlpha secret\n"
    alpha_entry, alpha_files = _entry("secret", alpha_body)

    alpha = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[alpha_entry])},
        skills_by_uri={alpha_entry.uri: alpha_entry},
        resources={k: (v, "text/markdown") for k, v in alpha_files.items()},
    )
    beta = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[])},
        skills_by_uri={},
        resources={},
    )
    plain = _FakeServer(skills_capable=False)

    # Tool runtime hidden when no server supports skills.
    no_skills_agg = _FakeAggregator({"plain": plain})
    no_skills_runtime = McpSkillsToolRuntime(no_skills_agg)
    assert no_skills_runtime.tools == []
    assert no_skills_runtime.owns_tool(READ_MCP_SKILL_TOOL_NAME) is False

    # Tool runtime visible when capable servers exist.
    agg = _FakeAggregator({"alpha": alpha, "beta": beta})
    runtime = McpSkillsToolRuntime(agg)
    assert len(runtime.tools) == 1
    assert runtime.tools[0].name == build_mcp_skills_tool().name
    assert runtime.owns_tool(READ_MCP_SKILL_TOOL_NAME) is True

    # Attempting to read alpha's URI through server="beta" must fail and NEVER touch alpha.
    res = await runtime.call_tool(
        READ_MCP_SKILL_TOOL_NAME,
        {"server": "beta", "uri": alpha_entry.uri},
    )
    assert res.is_error is True
    assert alpha.calls == []
    assert beta.calls == [("skills/get", alpha_entry.uri)]

    # Cleanup methods clear state cleanly.
    await agg.mcp_skills.read_skill_or_file("alpha", uri=alpha_entry.uri)
    assert len(agg.mcp_skills.active_mcp_skills()) == 1
    agg.mcp_skills.mark_stale("alpha")
    agg.mcp_skills.clear_active_windows()
    assert agg.mcp_skills.active_mcp_skills() == ()
    agg.mcp_skills.clear_server("alpha")
    assert agg.mcp_skills.active_mcp_skills() == ()


@pytest.mark.asyncio
async def test_ttl_expiration_and_mark_stale_refresh() -> None:
    v1, _ = _entry("one", "---\nname: one\ndescription: one\n---\n")
    v2, _ = _entry("two", "---\nname: two\ndescription: two\n---\n")
    server = _FakeServer(
        list_pages={
            None: ListSkillsResult.model_validate(
                {"skills": [v1.model_dump(by_alias=True)], "ttlMs": 1000}
            )
        }
    )
    agg = _FakeAggregator({"s1": server})

    await agg.mcp_skills.ensure_fresh_registries()
    assert [s.uri for s in agg._mcp_skill_registries["s1"].skills] == [v1.uri]

    # Swap server catalog; without stale/expiry, ensure_fresh_registries is a no-op.
    server.list_pages[None] = ListSkillsResult.model_validate(
        {"skills": [v2.model_dump(by_alias=True)], "ttlMs": 1000}
    )
    await agg.mcp_skills.ensure_fresh_registries()
    assert [s.uri for s in agg._mcp_skill_registries["s1"].skills] == [v1.uri]

    # mark_stale triggers refresh on next ensure_fresh_registries.
    agg.mcp_skills.mark_stale("s1")
    await agg.mcp_skills.ensure_fresh_registries()
    assert [s.uri for s in agg._mcp_skill_registries["s1"].skills] == [v2.uri]

    # Simulate TTL expiration by backdating fetched_at.
    old_reg = agg._mcp_skill_registries["s1"]
    agg._mcp_skill_registries["s1"] = McpSkillRegistry(
        server_name=old_reg.server_name,
        server_version=old_reg.server_version,
        skills=old_reg.skills,
        fetched_at=time.monotonic() - 10.0,
        ttl_ms=0,
        cache_scope=old_reg.cache_scope,
        directory_read=old_reg.directory_read,
    )
    server.list_pages[None] = ListSkillsResult.model_validate(
        {"skills": [v1.model_dump(by_alias=True)], "ttlMs": 0}
    )
    await agg.mcp_skills.ensure_fresh_registries()
    assert [s.uri for s in agg._mcp_skill_registries["s1"].skills] == [v1.uri]


@pytest.mark.asyncio
async def test_byte_cache_hit_verifies_current_size_and_frontmatter() -> None:
    md_text = "---\nname: alpha\ndescription: v1\n---\nHello\n"
    entry_v1, files = _entry("alpha", md_text, frontmatter={"name": "alpha", "description": "v1"})
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[entry_v1])},
        resources={k: (v, "text/markdown") for k, v in files.items()},
    )
    agg = _FakeAggregator({"s1": server})
    await agg.mcp_skills.ensure_fresh_registries()

    first = await agg.mcp_skills.read_skill_or_file("s1", uri=entry_v1.uri)
    assert "Hello" in (first.text or "")

    # Same digest in cache, but catalog now declares a different size & frontmatter description.
    agg.mcp_skills.clear_active_windows()
    assert entry_v1.resources != "dynamic"
    bad_entry = entry_v1.model_copy(
        update={
            "frontmatter": {"name": "alpha", "description": "v2"},
            "resources": [
                entry_v1.resources[0].model_copy(update={"size": len(md_text.encode()) + 1})
            ],
        }
    )
    server.list_pages[None] = ListSkillsResult(skills=[bad_entry])
    server.skills_by_uri[entry_v1.uri] = bad_entry
    agg.mcp_skills.mark_stale("s1")
    await agg.mcp_skills.ensure_fresh_registries()

    with pytest.raises(McpSkillDriftError):
        await agg.mcp_skills.read_skill_or_file("s1", uri=entry_v1.uri)


@pytest.mark.asyncio
async def test_fresh_top_level_reload_picks_up_refreshed_listed_version() -> None:
    v1_text = "---\nname: alpha\ndescription: v1\n---\nVersion 1\n"
    v2_text = "---\nname: alpha\ndescription: v2\n---\nVersion 2\n"
    entry_v1, res_v1 = _entry("alpha", v1_text, frontmatter={"name": "alpha", "description": "v1"})
    entry_v2, res_v2 = _entry("alpha", v2_text, frontmatter={"name": "alpha", "description": "v2"})
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[entry_v1])},
        resources={k: (v, "text/markdown") for k, v in res_v1.items()},
    )
    agg = _FakeAggregator({"s1": server})
    await agg.mcp_skills.ensure_fresh_registries()

    r1 = await agg.mcp_skills.read_skill_or_file("s1", uri=entry_v1.uri)
    assert "Version 1" in (r1.text or "")

    server.list_pages[None] = ListSkillsResult(skills=[entry_v2])
    server.resources.update({k: (v, "text/markdown") for k, v in res_v2.items()})
    agg.mcp_skills.mark_stale("s1")
    await agg.mcp_skills.ensure_fresh_registries()

    r2 = await agg.mcp_skills.read_skill_or_file("s1", uri=entry_v1.uri)
    assert "Version 2" in (r2.text or "")


@pytest.mark.asyncio
async def test_failed_refresh_preserves_last_good_catalog_and_recovers() -> None:
    v1, _ = _entry("one", "---\nname: one\ndescription: one\n---\n")
    v2, _ = _entry("two", "---\nname: two\ndescription: two\n---\n")
    server = _FakeServer(list_pages={None: ListSkillsResult(skills=[v1])})
    agg = _FakeAggregator({"s1": server})
    await agg.mcp_skills.ensure_fresh_registries()
    assert [s.uri for s in agg._mcp_skill_registries["s1"].skills] == [v1.uri]

    # Simulate transient skills/list outage on refresh.
    server.list_pages[None] = RuntimeError("temporary 503")
    agg.mcp_skills.mark_stale("s1")
    await agg.mcp_skills.ensure_fresh_registries()
    # Healthy catalog must NOT be wiped to empty.
    assert [s.uri for s in agg._mcp_skill_registries["s1"].skills] == [v1.uri]

    # Restore server and verify explicit list_skills recovers immediately.
    server.list_pages[None] = ListSkillsResult(skills=[v2])
    listed = await agg.mcp_skills.list_skills("s1")
    assert [s.uri for s in listed.skills] == [v2.uri]


@pytest.mark.asyncio
async def test_registry_refresh_drops_previews_but_keeps_loaded_skill_text() -> None:
    previewed, previewed_files = _entry(
        "previewed",
        "---\nname: previewed\ndescription: d\n---\nold\n",
        frontmatter={"name": "previewed", "description": "d"},
        dynamic=True,
    )
    loaded, loaded_files = _entry(
        "loaded",
        "---\nname: loaded\ndescription: d\n---\nold\n",
        frontmatter={"name": "loaded", "description": "d"},
        dynamic=True,
    )
    server = _FakeServer(
        list_pages={None: ListSkillsResult(skills=[previewed, loaded])},
        skills_by_uri={previewed.uri: previewed, loaded.uri: loaded},
        resources={u: (v, "text/markdown") for u, v in (previewed_files | loaded_files).items()},
    )
    runtime = _FakeAggregator({"srv": server}).mcp_skills
    await runtime.read_skill_or_file("srv", uri=loaded.uri)
    await runtime.preview_skill_markdown("srv", previewed.uri)
    for entry in (previewed, loaded):
        server.resources[entry.uri] = (
            f"---\nname: {entry.frontmatter['name']}\ndescription: d\n---\nnew\n",
            "text/markdown",
        )

    runtime.mark_stale("srv")
    await runtime.list_skills("srv")

    assert "new" in await runtime.preview_skill_markdown("srv", previewed.uri)
    assert "old" in await runtime.preview_skill_markdown("srv", loaded.uri)


@pytest.mark.asyncio
async def test_unreachable_server_is_not_reported_as_lacking_skills() -> None:
    aggregator = _FakeAggregator({"srv": _FakeServer()})
    aggregator.cached_capabilities = lambda server_name: None  # type: ignore[method-assign]

    with pytest.raises(McpSkillError, match="is unavailable"):
        await aggregator.mcp_skills.list_skills("srv")
