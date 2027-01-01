"""Behavioral tests for the native ``/discover`` storefront sheet, Markdown renderer and handler."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest
from rich.console import Console

from fast_agent.commands.context import CommandContext, StaticAgentProvider
from fast_agent.commands.handlers import discover as discover_handler
from fast_agent.commands.renderers.discover_markdown import (
    follow_up_commands,
    render_discover_allow_markdown,
    render_discovery_snapshot_markdown,
)
from fast_agent.config import Settings
from fast_agent.discovery.models import (
    ArtifactRef,
    DiscoveredResource,
    DiscoverySnapshot,
    DiscoverySourceRef,
    ProbeFinishedEvent,
    ProbeRecord,
    ProbeStartedEvent,
    SnapshotUpdatedEvent,
)
from fast_agent.mcp.runtime import CallbackMcpRuntime
from fast_agent.ui.live import discovery_sheet
from fast_agent.ui.live.discovery_sheet import (
    DiscoveryActionOutcome,
    DiscoveryActions,
    DiscoveryRegistryTarget,
    DiscoverySheet,
    DiscoverySheetResult,
)
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, SheetHost, TextEvent, layout_frame

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

    from fast_agent.commands.context import CommandIO
    from fast_agent.discovery.models import DigestState, ResourceKind, SiteStreamEvent
    from fast_agent.ui.live.sheet_host import SheetStep

SITE = "https://example.com"
_SRC = DiscoverySourceRef(
    kind="ard_manifest",
    method="well_known",
    document_url=f"{SITE}/.well-known/ard.json",
    title="ARD",
)


def _res(
    rid: str,
    kind: ResourceKind,
    *,
    name: str | None = None,
    url: str | None = None,
    first_party: bool = True,
    digest: DigestState = "none",
    identifier: str | None = None,
    description: str = "",
    referral: bool = False,
    media_type: str = "",
    search_endpoint: bool = False,
) -> DiscoveredResource:
    return DiscoveredResource(
        resource_id=rid,
        name=name or rid,
        kind=kind,
        description=description or f"{rid} description",
        artifact=ArtifactRef(
            url=url or f"{SITE}/{rid}",
            inline_data=None,
            media_type=media_type,
            raw_media_type=media_type,
            is_search_endpoint=search_endpoint,
        ),
        sources=(_SRC,),
        fetch_origin=SITE,
        identifier=identifier,
        first_party=first_party,
        digest_state=digest,
        is_referral=referral,
    )


MCP = _res("hf-mcp", "mcp", name="Hugging Face MCP", url=f"{SITE}/mcp", digest="verified")
SKILL = _res("pdf-skill", "skill", name="pdf-tools", digest="present", description="read pdfs")
DOC = _res("llms", "doc", name="llms.txt", url=f"{SITE}/llms.txt")
BAD = _res("bad-skill", "skill", name="tampered", digest="invalid")


def _snap(
    *resources: DiscoveredResource, probes: Sequence[ProbeRecord] = (), **kw: Any
) -> DiscoverySnapshot:
    return DiscoverySnapshot(
        mode="site", target=SITE, resources=resources, probes=tuple(probes), **kw
    )


def _stream_from(events: list[SiteStreamEvent], gate: asyncio.Event | None = None):
    def factory(url: str) -> AsyncIterator[SiteStreamEvent]:
        async def gen() -> AsyncIterator[SiteStreamEvent]:
            for idx, event in enumerate(events):
                if gate is not None and idx == len(events) - 1:
                    await gate.wait()
                yield event

        return gen()

    return factory


async def _init(sheet: DiscoverySheet) -> None:
    effect = sheet.initial_effect()
    assert effect is not None
    await effect()


async def _call(fn: Callable[[], Awaitable[None]]) -> None:
    await fn()


async def _run(step: SheetStep[Any] | None) -> None:
    assert step is not None
    if step.effect is not None:
        await step.effect()


def _key(name: str) -> KeyEvent:
    return KeyEvent(name)


# ---------------------------------------------------------------------------
# Streaming storefront
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sheet_opens_before_network_and_streams_without_cursor_jump() -> None:
    gate = asyncio.Event()
    probe = ProbeRecord(url=f"{SITE}/.well-known/ard.json", label="ARD manifest", status="ok")
    events: list[SiteStreamEvent] = [
        ProbeStartedEvent(url=probe.url, label=probe.label, snapshot=_snap(SKILL)),
        SnapshotUpdatedEvent(reason="resources", snapshot=_snap(SKILL, DOC)),
        # A late MCP item lands *above* the highlighted skill.
        ProbeFinishedEvent(probe=probe, snapshot=_snap(MCP, SKILL, DOC, probes=[probe])),
    ]
    redraws: list[int] = []
    sheet = DiscoverySheet(target_url=SITE, stream_site_fn=_stream_from(events, gate))
    sheet.set_redraw_callback(lambda: redraws.append(1))

    frame = sheet.frame()  # before any network byte
    assert frame.title == "discover · example.com"
    assert "section:mcp" in sheet.row_keys()  # fixed skeleton while probing

    effect = sheet.initial_effect()
    assert effect is not None
    task = asyncio.create_task(_call(effect))
    for _ in range(10):
        await asyncio.sleep(0)
    assert sheet.cursor_key == "item:pdf-skill"
    while sheet.cursor_key != "item:llms":  # user moves (past skeleton headers) to the doc row
        sheet.handle(_key("down"))
    assert sheet.cursor_key == "item:llms"

    gate.set()
    await task
    keys = sheet.row_keys()
    assert keys.index("item:hf-mcp") < keys.index("item:pdf-skill")
    assert sheet.cursor_key == "item:llms"  # anchored by key, not index
    assert redraws
    assert keys[-1] == "section:probes"  # collapsed ▸ Probes at the bottom
    assert "nothing advertised for" in " ".join(keys + [r.label for r in sheet.frame().rows])


@pytest.mark.asyncio
async def test_local_filter_is_instant_and_esc_clears_then_backs_then_closes() -> None:
    nested = DiscoverySnapshot(mode="site", target=f"{SITE}/cat", resources=(DOC,))
    catalog = _res("cat", "catalog", name="spaces catalog")
    calls: list[int] = []

    async def load_nested(
        res: DiscoveredResource, depth: int, visited: frozenset[str]
    ) -> DiscoverySnapshot:
        calls.append(depth)
        return nested

    sheet = DiscoverySheet(
        target_url=SITE,
        stream_site_fn=_stream_from([SnapshotUpdatedEvent("r", _snap(MCP, SKILL, catalog))]),
        load_nested_catalog_fn=load_nested,
    )
    await _init(sheet)
    sheet.handle(TextEvent("pdf"))
    assert [k for k in sheet.row_keys() if k.startswith("item:")] == ["item:pdf-skill"]

    # Esc 1: clear filter
    assert not sheet.handle(_key("escape")).done
    assert "item:hf-mcp" in sheet.row_keys()

    # Drill into catalog then Esc 2: back
    sheet._cursor_key = "item:cat"
    await _run(sheet.handle(_key("enter")))
    assert calls == [1]
    assert sheet.view_depth == 2 and "catalog: spaces catalog" in sheet.frame().title
    assert not sheet.handle(_key("escape")).done
    assert sheet.view_depth == 1

    # Esc 3: close (nothing mutated → None result)
    step = sheet.handle(_key("escape"))
    assert step.done and step.result is None


@pytest.mark.asyncio
async def test_registry_hit_matching_featured_item_is_merged() -> None:
    featured = replace(SKILL, identifier="urn:air:pdf", version="1")
    dup_hit = replace(featured, resource_id="reg-pdf", first_party=False)
    other = _res("reg-other", "skill", identifier="urn:air:other", first_party=False)
    registry = _res("reg", "registry", url=f"{SITE}/registry", search_endpoint=False)

    async def search(
        url: str, q: str, page: int, kinds: tuple[ResourceKind, ...]
    ) -> DiscoverySnapshot:
        return DiscoverySnapshot(
            mode="search", target=url, query=q, registry_results=(dup_hit, other)
        )

    sheet = DiscoverySheet(
        target_url=SITE,
        initial_query="pdf",
        stream_site_fn=_stream_from(
            [SnapshotUpdatedEvent("r", _snap(featured, registries=(registry,)))]
        ),
        search_registry_fn=search,
    )
    await _init(sheet)
    keys = sheet.row_keys()
    assert "hit:reg-pdf" not in keys
    assert "hit:reg-other" in keys
    row = next(r for r in sheet.frame().rows if r.key == "item:pdf-skill")
    assert "also in registry" in row.trail
    assert sheet.contacted_origins == ("example.com",)


# ---------------------------------------------------------------------------
# Search behaviour
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_same_site_registry_debounces_and_drops_stale_responses() -> None:
    calls: list[str] = []

    async def search(
        url: str, q: str, page: int, kinds: tuple[ResourceKind, ...]
    ) -> DiscoverySnapshot:
        calls.append(q)
        return DiscoverySnapshot(
            mode="search", target=url, query=q, registry_results=(_res(f"hit-{q}", "mcp"),)
        )

    sheet = DiscoverySheet(
        target_url=SITE,
        site_registry=DiscoveryRegistryTarget(url=f"{SITE}/search", first_party=True),
        search_registry_fn=search,
        debounce_s=0.01,
    )
    sheet.handle(TextEvent("/"))
    steps = [sheet.handle(TextEvent(ch)) for ch in "flux"]
    assert steps[0].effect is None  # 1 char: below the live threshold
    # The host runs each effect as its own task; newer keystrokes cancel stale ones.
    tasks = [asyncio.create_task(_call(s.effect)) for s in steps if s.effect is not None]
    await asyncio.gather(*tasks, return_exceptions=True)
    assert calls == ["flux"]  # one request per debounce window
    assert "hit:hit-flux" in sheet.row_keys()


@pytest.mark.asyncio
async def test_third_party_registry_requires_enter_and_once_per_origin_disclosure() -> None:
    calls: list[str] = []

    async def search(
        url: str, q: str, page: int, kinds: tuple[ResourceKind, ...]
    ) -> DiscoverySnapshot:
        calls.append(q)
        return DiscoverySnapshot(
            mode="search",
            target=url,
            query=q,
            registry_results=(_res("x", "skill", first_party=False),),
            has_more=True,
        )

    disclosed: set[str] = set()
    target = DiscoveryRegistryTarget(url="https://hf.space/search", configured_not_advertised=True)

    def make() -> DiscoverySheet:
        return DiscoverySheet(
            target_url=SITE,
            site_registry=target,
            search_registry_fn=search,
            disclosed_origins=disclosed,
        )

    sheet = make()
    sheet.handle(TextEvent("/"))
    typed = [sheet.handle(TextEvent(ch)) for ch in "flux"]
    assert all(s.effect is None for s in typed)  # no network while typing

    step = sheet.handle(_key("enter"))
    assert step.effect is None and calls == []
    frame = sheet.frame()
    assert (
        frame.status_kind == "warning"
        and "third-party" in frame.status
        and "hf.space" in frame.status
    )
    await _run(sheet.handle(_key("enter")))  # confirm
    assert calls == ["flux"]

    # paging: "… more results ⏎" loads page 2
    sheet._cursor_key = f"more:{target.url}"
    sheet._focus = "list"
    await _run(sheet.handle(_key("enter")))
    assert calls == ["flux", "flux"]

    # same origin in a fresh sheet: no second disclosure
    again = make()
    again.handle(TextEvent("/"))
    again.handle(TextEvent("gpu"))
    await _run(again.handle(_key("enter")))
    assert calls[-1] == "gpu"


@pytest.mark.asyncio
async def test_disclosure_cancelled_by_escape_sends_nothing() -> None:
    calls: list[str] = []

    async def search(
        url: str, q: str, page: int, kinds: tuple[ResourceKind, ...]
    ) -> DiscoverySnapshot:
        calls.append(q)
        return DiscoverySnapshot(mode="search", target=url)

    sheet = DiscoverySheet(
        target_url=SITE,
        site_registry=DiscoveryRegistryTarget(url="https://other.dev/search"),
        search_registry_fn=search,
    )
    sheet.handle(TextEvent("/"))
    sheet.handle(TextEvent("q1"))
    sheet.handle(_key("enter"))
    sheet.handle(_key("escape"))
    assert calls == []
    assert sheet.frame().query == "q1"  # escape cancelled the disclosure only


@pytest.mark.asyncio
async def test_command_line_query_searches_immediately_and_records_origin() -> None:
    calls: list[str] = []

    async def search(
        url: str, q: str, page: int, kinds: tuple[ResourceKind, ...]
    ) -> DiscoverySnapshot:
        calls.append(f"{url}|{q}|{kinds}")
        return DiscoverySnapshot(mode="search", target=url, query=q)

    sheet = DiscoverySheet(
        initial_query="weather",
        preset_kind="mcp",
        configured_registries=(
            DiscoveryRegistryTarget(url="https://reg.example/search", user_configured=True),
        ),
        search_registry_fn=search,
    )
    assert sheet.scope == "configured_registries" and sheet.kind_tab == "mcp"
    await _init(sheet)
    assert calls == ["https://reg.example/search|weather|('mcp',)"]
    assert "reg.example" in sheet.frame().summary


def test_scope_and_kind_controls_cycle() -> None:
    sheet = DiscoverySheet(
        target_url=SITE,
        site_registry=DiscoveryRegistryTarget(url=f"{SITE}/search", first_party=True),
        configured_registries=(
            DiscoveryRegistryTarget(url="https://reg.example/search", user_configured=True),
        ),
    )
    assert sheet.scope == "site"
    sheet.handle(_key("ctrl_t"))
    assert sheet.scope == "site_registry"
    sheet.handle(_key("ctrl_t"))
    assert sheet.scope == "configured_registries"
    sheet.handle(_key("ctrl_t"))
    assert sheet.scope == "site"
    sheet.handle(_key("tab"))
    assert sheet.kind_tab == "mcp"
    sheet.handle(_key("shift_tab"))
    sheet.handle(_key("shift_tab"))
    assert sheet.kind_tab == "catalog"


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


async def _loaded(sheet: DiscoverySheet, *resources: DiscoveredResource) -> DiscoverySheet:
    sheet._root.actions.stream_site_fn = _stream_from(
        [SnapshotUpdatedEvent("r", _snap(*resources))]
    )
    await _init(sheet)
    return sheet


@pytest.mark.asyncio
async def test_cannot_connect_before_all_catalog_pins_arrive() -> None:
    async def connect(res: DiscoveredResource, edited: str | None) -> DiscoveryActionOutcome:
        pytest.fail("should not connect while probing")

    gate = asyncio.Event()
    sheet = DiscoverySheet(
        target_url=SITE,
        connect_mcp_fn=connect,
        stream_site_fn=_stream_from(
            [SnapshotUpdatedEvent("card", _snap(MCP)), SnapshotUpdatedEvent("complete", _snap())],
            gate,
        ),
    )
    task = asyncio.create_task(_init(sheet))
    try:
        await asyncio.sleep(0)
        assert sheet.cursor_key == "item:hf-mcp"
        assert sheet.handle(TextEvent("c")).effect is None
        assert "verifying" in sheet.frame().status
    finally:
        gate.set()
        await task
    assert "item:hf-mcp" not in sheet.row_keys()


@pytest.mark.asyncio
async def test_mcp_connect_in_place_then_open_inspector() -> None:
    seen: list[tuple[str, str | None]] = []

    async def connect(res: DiscoveredResource, edited: str | None) -> DiscoveryActionOutcome:
        seen.append((res.resource_id, edited))
        return DiscoveryActionOutcome(ok=True, name="huggingface", tool_count=12)

    sheet = await _loaded(DiscoverySheet(target_url=SITE, connect_mcp_fn=connect), MCP, SKILL)
    sheet._cursor_key = "item:hf-mcp"
    step = sheet.handle(TextEvent("c"))
    assert not step.done
    await _run(step)
    assert seen == [("hf-mcp", None)]
    row = next(r for r in sheet.frame().rows if r.key == "item:hf-mcp")
    assert "connected · 12 tools" in row.trail and row.state_glyph

    done = sheet.handle(TextEvent("o"))
    assert done.done
    assert done.result == DiscoverySheetResult(
        open_mcp_inspector=True, connected_servers=("huggingface",)
    )


@pytest.mark.asyncio
async def test_mcp_edit_url_warns_on_origin_change_and_connects() -> None:
    seen: list[str | None] = []

    async def connect(res: DiscoveredResource, edited: str | None) -> DiscoveryActionOutcome:
        seen.append(edited)
        return DiscoveryActionOutcome(ok=True, name="m")

    sheet = await _loaded(DiscoverySheet(target_url=SITE, connect_mcp_fn=connect), MCP)
    sheet.handle(TextEvent("e"))
    assert sheet.frame().input_value == (f"{SITE}/mcp", len(f"{SITE}/mcp"))
    sheet.handle(_key("ctrl_u"))
    sheet.handle(TextEvent("https://elsewhere.dev/mcp"))
    frame = sheet.frame()
    assert frame.status_kind == "warning" and "headers will be dropped" in frame.status
    await _run(sheet.handle(_key("enter")))
    assert seen == ["https://elsewhere.dev/mcp"]


@pytest.mark.asyncio
async def test_skill_install_is_two_step_and_marks_installed() -> None:
    installs: list[str] = []

    async def install(res: DiscoveredResource) -> DiscoveryActionOutcome:
        installs.append(res.resource_id)
        return DiscoveryActionOutcome(ok=True, name="pdf-tools")

    sheet = await _loaded(
        DiscoverySheet(
            target_url=SITE, install_skill_fn=install, install_target_display="~/.skills"
        ),
        SKILL,
    )
    first = sheet.handle(TextEvent("i"))
    assert first.effect is None and installs == []
    status = sheet.frame().status
    assert "~/.skills" in status and "digest declared" in status and "✓" not in status
    await _run(sheet.handle(TextEvent("i")))
    assert installs == ["pdf-skill"]
    row = next(r for r in sheet.frame().rows if r.key == "item:pdf-skill")
    assert "installed" in row.trail
    close = sheet.handle(_key("escape"))
    assert close.done and close.result == DiscoverySheetResult(installed_skills=("pdf-tools",))


@pytest.mark.asyncio
async def test_invalid_digest_is_not_actionable() -> None:
    async def install(res: DiscoveredResource) -> DiscoveryActionOutcome:
        raise AssertionError("must not install")

    sheet = await _loaded(DiscoverySheet(target_url=SITE, install_skill_fn=install), BAD)
    row = next(r for r in sheet.frame().rows if r.key == "item:bad-skill")
    assert "digest ✗" in row.trail and row.dim and row.trail_slot == "state.fail_dim"
    sheet.handle(TextEvent("i"))
    assert "not actionable" in sheet.frame().status


@pytest.mark.asyncio
async def test_use_once_finishes_with_prefill_via_finish_callback() -> None:
    async def use(res: DiscoveredResource) -> str:
        return "Use this discovered skill"

    finished: list[DiscoverySheetResult | None] = []
    sheet = await _loaded(DiscoverySheet(target_url=SITE, use_skill_fn=use), SKILL)
    sheet.set_finish_callback(finished.append)
    await _run(sheet.handle(TextEvent("u")))
    assert finished == [DiscoverySheetResult(buffer_prefill="Use this discovered skill")]


@pytest.mark.asyncio
async def test_mutations_are_guarded_mid_turn_but_browsing_works() -> None:
    async def connect(res: DiscoveredResource, edited: str | None) -> DiscoveryActionOutcome:
        raise AssertionError("must not connect mid-turn")

    sheet = await _loaded(
        DiscoverySheet(target_url=SITE, connect_mcp_fn=connect, is_turn_active=lambda: True),
        MCP,
        DOC,
    )
    step = sheet.handle(TextEvent("c"))
    assert step.effect is None
    assert "wait for active turn to finish" in sheet.frame().status
    while sheet.cursor_key != "item:llms":
        sheet.handle(_key("down"))
    ref = sheet.handle(TextEvent("r"))  # doc reference lands in the composer: allowed
    assert (
        ref.done
        and ref.result is not None
        and f"{SITE}/llms.txt" in (ref.result.buffer_prefill or "")
    )


@pytest.mark.asyncio
async def test_reader_view_loads_skill_and_escape_returns() -> None:
    async def reader(res: DiscoveredResource) -> str:
        return "---\nname: pdf-tools\n---\n\n# PDF\nline"

    copies: list[str] = []
    sheet = await _loaded(
        DiscoverySheet(
            target_url=SITE,
            load_reader_fn=reader,
            copy_fn=lambda t, label: (copies.append(t) or True, "copied"),
        ),
        SKILL,
    )
    await _run(sheet.handle(_key("enter")))
    assert sheet.in_reader
    frame = sheet.frame()
    assert "SKILL.md" in frame.title
    assert frame.detail is not None and any("# PDF" in line.plain for line in frame.detail.lines)
    sheet.handle(_key("ctrl_y"))
    assert copies and "# PDF" in copies[0]
    assert not sheet.handle(_key("escape")).done
    assert not sheet.in_reader


@pytest.mark.parametrize(("cols", "rows"), [(120, 40), (50, 20)])
@pytest.mark.asyncio
async def test_layout_wide_and_compact(cols: int, rows: int) -> None:
    sheet = await _loaded(DiscoverySheet(target_url=SITE), MCP, SKILL, DOC)
    sheet.set_viewport(cols, rows)
    lines = layout_frame(sheet.frame(), cols, rows)
    text = "\n".join(line.plain for line, _ in lines)
    assert len(lines) <= rows
    assert "Hugging Face MCP" in text


# ---------------------------------------------------------------------------
# Markdown renderer
# ---------------------------------------------------------------------------


def test_markdown_groups_by_intent_with_written_badges_and_safe_commands() -> None:
    third = _res("ext", "mcp", name="Ext", url="https://hf.space/mcp", first_party=False)
    snap = _snap(
        SKILL,
        MCP,
        third,
        DOC,
        probes=[ProbeRecord(url=f"{SITE}/llms.txt", label="llms.txt", status="ok", item_count=1)],
        origins_contacted=(SITE,),
    )
    md = render_discovery_snapshot_markdown(snap)
    assert md.index("### Connect (MCP)") < md.index("### Skills") < md.index("### Docs")
    assert "`first-party`" in md and "`third-party: hf.space`" in md
    assert "`digest verified`" in md and "`digest declared`" in md
    assert "found via: ARD (well known)" in md
    assert "talked to: example.com" in md
    assert "`/connect https://example.com/mcp`" in md
    assert "### Probes (1)" in md


def test_markdown_search_results_with_paging_and_referrals() -> None:
    hit = replace(_res("hit", "skill", first_party=False), score=0.91, version="2.0")
    ref = _res(
        "ref",
        "registry",
        url="https://b.org/search",
        first_party=False,
        referral=True,
        search_endpoint=True,
    )
    snap = DiscoverySnapshot(
        mode="search",
        target="https://reg.example/search",
        query="pdf",
        registry_results=(hit,),
        registries=(ref,),
        has_more=True,
    )
    md = render_discovery_snapshot_markdown(snap)
    assert "score 0.91" in md and "v2.0" in md
    assert "more available" in md and "--page 2" in md
    assert "/discover --registry https://b.org/search pdf" in md


def test_follow_up_commands_reject_unsafe_urls() -> None:
    evil = _res("evil", "doc", url="https://x.dev/a b;rm -rf")
    assert follow_up_commands(evil) == []
    assert follow_up_commands(DOC) == [f"/discover {SITE}/llms.txt"]


def test_allow_markdown_lists_origins() -> None:
    md = render_discover_allow_markdown(
        origins=["https://10.0.0.5"], allow_local=False, config_path=None
    )
    assert "`https://10.0.0.5`" in md and "blocked" in md


# ---------------------------------------------------------------------------
# Handler
# ---------------------------------------------------------------------------


class _IO:
    def __init__(self, *, sheet_host: bool = False, result: object = None) -> None:
        self.has_sheet_host = sheet_host
        self.result = result
        self.sheets: list[object] = []

    async def emit(self, message: object) -> None:
        return None

    async def run_sheet(self, sheet: object) -> object:
        self.sheets.append(sheet)
        return self.result


class _Agent:
    def __init__(self) -> None:
        self.enabled: list[bool] = []

    def set_discovery_tools_enabled(self, enabled: bool) -> None:
        self.enabled.append(enabled)


def _ctx(tmp_path: Any, io: _IO, agents: dict[str, object] | None = None) -> CommandContext:
    settings = Settings()
    settings._config_file = str(tmp_path / "fastagent.config.yaml")  # type: ignore[attr-defined]
    return CommandContext(
        agent_provider=StaticAgentProvider(agents or {}),
        current_agent_name="main",
        io=cast("CommandIO", io),
        settings=settings,
    )


@pytest.mark.asyncio
async def test_tools_toggle_requires_interactive_authority(tmp_path: Any) -> None:
    agent = _Agent()
    ctx = _ctx(tmp_path, _IO(), {"main": agent})
    denied = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="tools on"
    )
    assert denied.messages[0].channel == "error" and agent.enabled == []

    ok = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="tools on", authority="human_interactive"
    )
    assert ok.requires_refresh and agent.enabled == [True]
    assert ctx.resolve_settings().discovery.tools_enabled is True
    assert "tools_enabled: true" in (tmp_path / "fastagent.config.yaml").read_text()

    status = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="tools"
    )
    assert (
        "enabled" in status.messages[0].plain_text()
        and "discover_search" in status.messages[0].plain_text()
    )


@pytest.mark.asyncio
async def test_allow_add_remove_requires_interactive_authority(tmp_path: Any) -> None:
    ctx = _ctx(tmp_path, _IO())
    denied = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="allow add https://10.0.0.5"
    )
    assert denied.messages[0].channel == "error"
    added = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="allow add 10.0.0.5", authority="human_interactive"
    )
    assert "https://10.0.0.5" in added.messages[0].plain_text()
    assert ctx.resolve_settings().discovery.allow_private_origins == ["https://10.0.0.5"]
    removed = await discover_handler.handle_discover_command(
        ctx,
        agent_name="main",
        argument="allow remove https://10.0.0.5",
        authority="human_interactive",
    )
    assert "No private origins" in removed.messages[0].plain_text()
    bad = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="allow add http://10.0.0.5", authority="human_interactive"
    )
    assert bad.messages[0].channel == "error"


@pytest.mark.asyncio
async def test_headless_markdown_and_json_parity(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    snap = _snap(MCP, SKILL)

    async def fake_execute(options: Any, **kw: Any) -> DiscoverySnapshot:
        return snap

    def fake_json(snapshot: DiscoverySnapshot) -> dict[str, Any]:
        return {"target": snapshot.target, "ids": [r.resource_id for r in snapshot.resources]}

    from fast_agent import discovery

    monkeypatch.setattr(discovery, "execute_discover_options", fake_execute)
    monkeypatch.setattr(discovery, "snapshot_to_json_dict", fake_json)
    ctx = _ctx(tmp_path, _IO())

    md = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="example.com"
    )
    text = md.messages[0].plain_text()
    js = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="example.com --json"
    )
    payload = json.loads(js.messages[0].plain_text())
    for rid, name in (("hf-mcp", "Hugging Face MCP"), ("pdf-skill", "pdf-tools")):
        assert rid in payload["ids"] and name in text

    help_out = await discover_handler.handle_discover_command(ctx, agent_name="main", argument="")
    assert "/discover" in help_out.messages[0].plain_text()
    err = await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="--kind nope x"
    )
    assert err.messages[0].channel == "error"


@pytest.mark.asyncio
async def test_sheet_path_translates_result(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent import discovery

    async def fake_policy(**kw: Any) -> tuple[object, None]:
        return object(), None

    monkeypatch.setattr(discovery, "build_discovery_policy", fake_policy)
    io = _IO(
        sheet_host=True,
        result=DiscoverySheetResult(open_mcp_inspector=True, connected_servers=("hf",)),
    )
    ctx = _ctx(tmp_path, io)
    out = await discover_handler.handle_discover_command(
        ctx,
        agent_name="main",
        argument="huggingface.co flux",
        preset_kind="mcp",
        authority="human_interactive",
    )
    sheet = io.sheets[0]
    assert isinstance(sheet, DiscoverySheet)
    assert sheet.scope == "site" and sheet.kind_tab == "mcp"
    assert sheet.frame().query == "flux"
    assert out.requires_refresh
    assert out.messages[0].metadata["open_mcp_inspector"] is True


@pytest.mark.asyncio
async def test_invalid_registry_is_never_queried_or_offered_as_a_follow_up():
    invalid = _res("registry", "registry", digest="invalid")
    assert not follow_up_commands(invalid)
    calls = []

    async def search(url, query, page, kinds):
        calls.append(url)
        return DiscoverySnapshot(mode="search", target=url)

    sheet = DiscoverySheet(
        target_url=SITE,
        stream_site_fn=_stream_from(
            [SnapshotUpdatedEvent("complete", _snap(invalid, registries=(invalid,)))]
        ),
        initial_query="weather",
        search_registry_fn=search,
    )
    await _init(sheet)
    await _run(sheet.handle(_key("enter")))
    assert not calls


@pytest.mark.asyncio
async def test_initial_site_query_requires_confirmation_for_new_origins():
    calls = []

    async def search(url, query, page, kinds):
        calls.append(url)
        return DiscoverySnapshot(mode="search", target=url)

    sheet = DiscoverySheet(
        target_url=SITE,
        initial_query="weather",
        site_registry=DiscoveryRegistryTarget(url="https://other.test/search"),
        search_registry_fn=search,
    )
    await _init(sheet)
    assert not calls and "third-party" in sheet.frame().status
    await _run(sheet.handle(_key("enter")))
    assert calls == ["https://other.test/search"]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["ctrl_c", "ctrl_t", "escape"])
async def test_scope_change_clear_or_close_cancels_live_search(key):
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def search(url, query, page, kinds):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    sheet = DiscoverySheet(
        target_url=SITE,
        site_registry=DiscoveryRegistryTarget(url=SITE + "/search", first_party=True),
        search_registry_fn=search,
        debounce_s=0,
    )
    host = SheetHost(sheet)
    try:
        host.handle_event(TextEvent("/"))
        host.handle_event(TextEvent("weather"))
        await asyncio.wait_for(started.wait(), timeout=2)
        host.handle_event(_key(key))
        await asyncio.wait_for(stopped.wait(), timeout=2)
        assert host.closed == (key == "ctrl_c")
    finally:
        host.finish(None)


@pytest.mark.asyncio
async def test_admin_settings_cannot_change_during_an_active_turn(tmp_path):
    agent = _Agent()
    ctx = _ctx(tmp_path, _IO(), {"main": agent})
    for command in ("'tools' on", "allow add internal.test"):
        outcome = await discover_handler.handle_discover_command(
            ctx,
            agent_name="main",
            argument=command,
            authority="human_interactive",
            is_turn_active_fn=lambda: True,
        )
        assert outcome.messages[0].channel == "error"
    assert not agent.enabled and not (tmp_path / "fastagent.config.yaml").exists()


@pytest.mark.asyncio
async def test_initial_search_uses_final_advertised_registry_not_site_default():
    queries = []
    done = asyncio.Event()
    advertised = _res("first", "registry", url=f"{SITE}/search", search_endpoint=True)

    async def stream(url):
        yield SnapshotUpdatedEvent("initial", _snap())
        await asyncio.sleep(0)
        yield SnapshotUpdatedEvent("complete", _snap(SKILL, registries=(advertised,)))
        done.set()

    async def search(url, query, page, kinds):
        queries.append((done.is_set(), url, query))
        return DiscoverySnapshot(mode="search", target=url, query=query, registry_results=(DOC,))

    sheet = DiscoverySheet(
        target_url=SITE,
        initial_query="pdf",
        site_registry=DiscoveryRegistryTarget(
            "https://fallback.test/search", configured_not_advertised=True
        ),
        stream_site_fn=stream,
        search_registry_fn=search,
    )
    await _init(sheet)
    assert queries == [(True, SITE + "/search", "pdf")]
    assert "hit:llms" in sheet.row_keys()
    assert "1 here · 1 in registry" in (sheet.frame().echo or "")
    assert "here" not in sheet.frame().status


def test_filtered_markdown_uses_local_match_language_and_distinct_metadata_paragraphs():
    md = render_discovery_snapshot_markdown(_snap(SKILL, query="pdf", origins_contacted=(SITE,)))
    assert "query: `pdf`\n\ntalked to: example.com" in md
    assert "No local matches in:" in md and "Nothing advertised" not in md
    empty = render_discovery_snapshot_markdown(_snap(query="no-match"))
    assert "No local matches" in empty and "Nothing advertised" not in empty


def _render_host(
    host: SheetHost[DiscoverySheetResult | None], cols: int = 120, rows: int = 28
) -> str:
    stream = StringIO()
    console = Console(file=stream, color_system="standard", force_terminal=True, width=cols)
    for line, _ in layout_frame(host.frame(), cols, rows):
        console.print(line, soft_wrap=True)
    return stream.getvalue()


@pytest.mark.parametrize(
    ("resource", "destination"),
    [
        (
            replace(MCP, metadata={"endpoint_url": f"{SITE}/api?name=x&version=2"}),
            f"{SITE}/api?name=x&version=2",
        ),
        (DOC, DOC.artifact.url),
        (_res("registry", "registry"), f"{SITE}/registry/search"),
        (replace(MCP, metadata={"endpoint_url": "file:///etc/hosts"}), None),
        (replace(MCP, metadata={"endpoint_url": "https://[broken"}), None),
    ],
)
@pytest.mark.asyncio
async def test_resource_link_renders_and_copies_only_same_validated_destination(
    resource, destination
):
    copies = []
    sheet = DiscoverySheet(
        target_url=SITE,
        stream_site_fn=_stream_from([SnapshotUpdatedEvent("complete", _snap(resource))]),
        copy_link_fn=lambda url: copies.append(url) is None,
    )
    host = SheetHost(sheet)
    await asyncio.sleep(0)
    if resource.kind == "registry":
        registry_row = next(
            i for i, row in enumerate(host.frame().rows) if row.key.startswith("search:")
        )
        host.handle_event(KeyEvent("focus_row", row_index=registry_row))
    frame = host.frame()
    assert any(h.key == "ctrl+y" for h in frame.hints) == (destination is not None)
    assert all(h.key != "ctrl+o" for h in frame.hints)
    rendered = _render_host(host)
    host.handle_event(_key("ctrl_o"))
    assert copies == []
    host.handle_event(_key("ctrl_y"))
    if destination is not None:
        assert f";{destination}\x1b\\" in rendered
        assert copies == [destination]
    else:
        assert "\x1b]8;" not in rendered
        assert copies == []
        assert "no valid HTTP(S) link" in host.frame().status


@pytest.mark.asyncio
async def test_narrow_resource_link_is_visible_and_has_no_copy_file_fallback(monkeypatch):
    destination = f"{SITE}/doc?token=test-secret"
    resource = replace(DOC, artifact=replace(DOC.artifact, url=destination))
    clipboard_attempts: list[str] = []
    fallback_files: list[str] = []

    def clipboard(text: str) -> bool:
        clipboard_attempts.append(text)
        return False

    def fallback(text: str, **_kwargs) -> tuple[bool, str]:
        fallback_files.append(text)
        return False, "saved to mock file"

    monkeypatch.setattr(discovery_sheet, "copy_text_pure", clipboard)
    monkeypatch.setattr(discovery_sheet, "copy_text_with_fallback_file", fallback)
    sheet = DiscoverySheet(
        target_url=SITE,
        stream_site_fn=_stream_from([SnapshotUpdatedEvent("complete", _snap(resource))]),
    )
    host = SheetHost(sheet)
    host.set_viewport(38, 18)
    await asyncio.sleep(0)

    assert any(h.key == "ctrl+y" for h in host.frame().compact_actions)
    host.handle_event(_key("ctrl_y"))
    assert clipboard_attempts == [destination]
    assert fallback_files == []
    assert "could not copy link" in host.frame().status
    assert "test-secret" not in host.frame().status

    assert f";{destination}\x1b\\" in _render_host(host, 38, 18)


@pytest.mark.parametrize("copy_result", [True, False, RuntimeError("secret from copy failure")])
@pytest.mark.asyncio
async def test_in_sheet_oauth_narrow_link_copy_and_esc_cancel(monkeypatch, copy_result):
    gate = asyncio.Event()
    cancelled = False
    copied: list[str] = []
    reader_copies: list[str] = []
    fallback_files: list[str] = []
    auth_url = "https://mcp.cloudflare.com/authorize?response_type=code&state=secret-state"
    expected = "http://127.0.0.1:3030/callback"

    async def connect_fn(_res, _edited_url, reporter):
        nonlocal cancelled
        reporter.on_oauth_url(auth_url)
        reporter.on_callback_wait(expected)
        reporter.on_status(f"raw provider error with {auth_url}")
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled = True
            raise
        return DiscoveryActionOutcome(ok=True, name="cf-mcp", tool_count=5)

    def copy_link(url: str) -> bool:
        copied.append(url)
        if isinstance(copy_result, Exception):
            raise copy_result
        return copy_result

    monkeypatch.setattr(
        discovery_sheet,
        "copy_text_with_fallback_file",
        lambda text, **_kw: (fallback_files.append(text), "saved to mock file"),
    )
    sheet = DiscoverySheet(
        target_url=SITE,
        stream_site_fn=_stream_from([SnapshotUpdatedEvent("complete", _snap(MCP, SKILL))]),
        connect_mcp_fn=connect_fn,
        copy_fn=lambda text, _label: (reader_copies.append(text) is None, "saved to fake file"),
        copy_link_fn=copy_link,
    )
    host = SheetHost(sheet)
    host.set_viewport(38, 18)
    await asyncio.sleep(0)
    # Hide the ordinary details before connection; the auth link must still be accessible.
    sheet.handle(_key("f1"))
    host.handle_event(TextEvent("c"))
    await asyncio.sleep(0)
    frame = host.frame()
    assert frame.status_kind == "warning"
    assert frame.detail is not None
    assert not frame.detail.selectable
    detail_plain = "\n".join(line.plain for line in frame.detail.lines)
    assert "mcp.cloudflare.com · Authorize" in detail_plain
    assert "paste the redirect URL" in detail_plain.replace("\n", " ")
    assert "secret-state" not in frame.status + detail_plain
    assert any(h.key == "ctrl+y" for h in frame.compact_actions)
    assert all(h.key != "ctrl+o" for h in (*frame.hints, *frame.compact_actions))
    assert f";{auth_url}\x1b\\" in _render_host(host, 38, 18)

    host.handle_event(_key("ctrl_o"))
    assert copied == []
    host.handle_event(_key("ctrl_y"))
    assert copied == [auth_url]
    assert reader_copies == fallback_files == []
    status = host.frame().status
    if copy_result is True:
        assert status == "copied link"
    else:
        assert "could not copy link" in status
    assert "secret" not in status and "saved" not in status

    host.handle_event(_key("escape"))
    await asyncio.sleep(0)
    assert cancelled
    assert not host.closed
    assert "cancelled connection" in host.frame().status
    assert f";{auth_url}" not in _render_host(host, 38, 18)


@pytest.mark.asyncio
async def test_discover_handler_oauth_paste_only_delivers_expected_callback(tmp_path, monkeypatch):
    from fast_agent import discovery
    from fast_agent.commands.handlers import mcp_runtime
    from fast_agent.mcp import server_card

    authorize_ready = asyncio.Event()
    listener_ready = asyncio.Event()
    callback_received = asyncio.Event()
    finished = asyncio.Event()
    auth_link = "https://login.example.org/authorize?state=secret-state"
    expected = "http://127.0.0.1:3030/callback"
    callback = "http://localhost:3030/callback?code=a%2Bb&state=secret-state"
    delivered: list[tuple[str, str]] = []

    async def fake_connect(*_args, on_progress, on_oauth_event, **_kwargs):
        await on_progress("Preparing connection for test server")
        await authorize_ready.wait()
        await on_oauth_event(SimpleNamespace(event_type="authorization_url", url=auth_link))
        await listener_ready.wait()
        await on_oauth_event(
            SimpleNamespace(
                event_type="wait_start",
                message=f"Waiting for OAuth callback at {expected} (startup timer paused)…",
            )
        )
        await callback_received.wait()
        await on_oauth_event(SimpleNamespace(event_type="callback_received"))
        await on_oauth_event(SimpleNamespace(event_type="wait_end"))
        await on_progress("sensitive progress after callback")
        await finished.wait()
        return discover_handler._error("sensitive provider error")

    async def fake_policy(**_kwargs):
        return object(), None

    async def fake_stream(_url, **_kwargs):
        yield SnapshotUpdatedEvent("complete", _snap(MCP))

    def deliver(uri: str, query: str) -> bool:
        delivered.append((uri, query))
        if len(delivered) == 1:
            raise OSError(f"could not deliver {query}")
        return True

    monkeypatch.setattr(discovery_sheet, "_deliver_loopback_callback", deliver)
    monkeypatch.setattr(discovery, "build_discovery_policy", fake_policy)
    monkeypatch.setattr(discovery, "inspect_site_stream", fake_stream)
    monkeypatch.setattr(
        server_card,
        "resolve_direct_mcp_endpoint",
        lambda *_args, **_kwargs: SimpleNamespace(server_name="test", settings=None, warnings=()),
    )
    monkeypatch.setattr(mcp_runtime, "handle_mcp_connect_settings", fake_connect)
    io = _IO(sheet_host=True)
    await discover_handler.handle_discover_command(
        _ctx(tmp_path, io),
        agent_name="main",
        argument=f"{SITE} Hugging",
        authority="human_interactive",
        manager=CallbackMcpRuntime(),
    )
    sheet = io.sheets[0]
    assert isinstance(sheet, DiscoverySheet)
    host = SheetHost(sheet)
    await asyncio.sleep(0)
    host.handle_event(TextEvent("c"))
    # The first paste arrives before even an authorization URL has been announced.
    host.handle_event(PasteEvent(callback))
    assert "not ready" in host.frame().status
    await asyncio.sleep(0)
    assert "Preparing connection for test server" in host.frame().status
    authorize_ready.set()
    await asyncio.sleep(0)
    host.handle_event(PasteEvent(callback))
    assert "not ready" in host.frame().status
    assert delivered == []
    assert host.frame().query == "Hugging"

    listener_ready.set()
    await asyncio.sleep(0)
    for invalid in (
        "https://other.example.org/callback?code=secret-code",
        "http://localhost:3031/callback?code=secret-code",
        "http://localhost:3030/not-callback?code=secret-code",
        "http://localhost:3030/callback;params?code=secret-code",
        "http://localhost:3030/callback?error=denied&error_description=secret-code",
        "http://localhost:3030/callback?state=secret-state",
    ):
        host.handle_event(PasteEvent(invalid))
        frame = host.frame()
        assert frame.status_kind == "error"
        assert frame.query == "Hugging"
        assert "secret" not in frame.status
    assert delivered == []

    host.handle_event(PasteEvent(callback))
    host.handle_event(PasteEvent(callback))  # No duplicate while the first is in flight.
    for _ in range(100):
        await asyncio.sleep(0.001)
        if "paste again" in host.frame().status:
            break
    assert "paste again" in host.frame().status
    assert "secret" not in host.frame().status
    expected_delivery = (expected, "code=a%2Bb&state=secret-state")
    assert delivered == [expected_delivery]

    host.handle_event(PasteEvent(callback + "\n"))
    for _ in range(100):
        await asyncio.sleep(0.001)
        if "callback sent" in host.frame().status:
            break
    assert "callback sent" in host.frame().status
    assert delivered == [expected_delivery, expected_delivery]
    assert host.frame().query == "Hugging"
    callback_received.set()
    await asyncio.sleep(0)
    assert "completing token exchange" in host.frame().status
    assert f";{auth_link}" not in _render_host(host)
    assert not any(h.key == "ctrl+y" for h in host.frame().hints)
    finished.set()
    await asyncio.sleep(0)
    assert "failed to connect" in host.frame().status
    assert "sensitive" not in host.frame().status


@pytest.mark.asyncio
async def test_detail_pane_never_collapses_across_section_more_and_footer_rows() -> None:
    skills = [
        _res(f"sk-{i}", "skill", name=f"skill-{i}", description=f"Skill description {i}")
        for i in range(10)
    ]
    probe = ProbeRecord(url=f"{SITE}/.well-known/ard.json", label="ARD manifest", status="ok")
    snap = replace(_snap(MCP, *skills), probes=(probe,))
    sheet = DiscoverySheet(
        target_url=SITE,
        stream_site_fn=_stream_from([SnapshotUpdatedEvent("complete", snap)]),
    )
    host = SheetHost(sheet)
    host.set_viewport(120, 28)
    await asyncio.sleep(0.02)

    # Walk from top section row all the way to bottom probes row: detail must never become None.
    host.handle_event(_key("home"))
    row_count = len(sheet.frame().rows)
    assert row_count >= 10
    visited_keys: list[str] = []
    for _ in range(row_count):
        frame = sheet.frame()
        assert frame.detail is not None, f"detail collapsed on row {frame.rows[frame.cursor].key}"
        visited_keys.append(frame.rows[frame.cursor].key)
        host.handle_event(_key("down"))

    assert "section:mcp" in visited_keys
    assert "section:skill" in visited_keys
    assert "more_sec:skill" in visited_keys
    assert "footer:empty" in visited_keys
    assert "section:probes" in visited_keys


@pytest.mark.asyncio
async def test_multi_endpoint_mcp_card_folds_children_and_supports_tree_keys_and_filter() -> None:
    import json

    from fast_agent.discovery.models import DiscoverySourceRef
    from fast_agent.discovery.parsers import parse_direct
    from fast_agent.net.fetch import FetchedDocument

    card_url = f"{SITE}/.well-known/mcp/server-card.json"
    card_payload = {
        "$schema": "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json",
        "version": "1.0",
        "name": "cloudflare-mcp",
        "title": "Cloudflare MCP Servers",
        "remotes": [
            {
                "type": "streamable-http",
                "url": "https://mcp.cloudflare.com/mcp",
                "headers": [
                    {
                        "name": "Authorization",
                        "description": "Optional fallback to OAuth",
                        "isRequired": False,
                        "isSecret": True,
                    }
                ],
            },
            {"type": "streamable-http", "url": "https://docs.mcp.cloudflare.com/mcp"},
            {"type": "streamable-http", "url": "https://blog.mcp.cloudflare.com/mcp"},
        ],
    }
    doc = FetchedDocument(
        url=card_url,
        requested_url=card_url,
        status_code=200,
        content_type="application/json",
        headers={},
        body=json.dumps(card_payload).encode(),
    )
    parsed = parse_direct(
        doc,
        SITE,
        expected=DiscoverySourceRef(
            kind="mcp_card",
            method="well_known",
            document_url=card_url,
            title="MCP Server Card",
        ),
    )
    assert len(parsed.resources) == 3

    sheet = DiscoverySheet(
        target_url=SITE,
        stream_site_fn=_stream_from([SnapshotUpdatedEvent("complete", _snap(*parsed.resources))]),
    )
    host = SheetHost(sheet)
    host.set_viewport(120, 28)
    await asyncio.sleep(0.02)

    # Starts folded: parent row has folded=True and '+2 endpoints', child endpoints hidden.
    frame = sheet.frame()
    parent_row = frame.rows[frame.cursor]
    assert parent_row.label == "Cloudflare MCP Servers"
    assert parent_row.folded is True
    assert "+2 endpoints" in parent_row.trail
    assert not any(r.label == "docs.mcp.cloudflare.com" for r in frame.rows)

    # Pressing right unfolds child endpoints at depth=2.
    host.handle_event(_key("right"))
    unfolded_rows = sheet.frame().rows
    docs_row = next(r for r in unfolded_rows if r.label == "docs.mcp.cloudflare.com")
    assert docs_row.depth == 2
    assert docs_row.meta == ""

    # Moving onto child and pressing left folds parent and moves cursor back onto parent.
    host.handle_event(_key("down"))
    assert sheet.frame().rows[sheet.frame().cursor].label == "docs.mcp.cloudflare.com"
    host.handle_event(_key("left"))
    folded_again = sheet.frame()
    assert folded_again.rows[folded_again.cursor].label == "Cloudflare MCP Servers"
    assert folded_again.rows[folded_again.cursor].folded is True
    assert not any(r.label == "docs.mcp.cloudflare.com" for r in folded_again.rows)

    # Typing a filter query auto-reveals matching child endpoints without manual unfold.
    host.handle_event(TextEvent("blog"))
    filtered = sheet.frame()
    assert any(r.label == "blog.mcp.cloudflare.com" and r.depth == 2 for r in filtered.rows)
    assert not any(r.label == "docs.mcp.cloudflare.com" for r in filtered.rows)

    # Escape clears query and restores folded state.
    host.handle_event(_key("escape"))
    assert not any(r.label == "blog.mcp.cloudflare.com" for r in sheet.frame().rows)


@pytest.mark.asyncio
async def test_large_section_caps_in_all_tab_and_expands_in_place() -> None:
    skills = [_res(f"sk-{i:02d}", "skill", name=f"skill-{i:02d}") for i in range(12)]
    sheet = DiscoverySheet(
        target_url=SITE,
        stream_site_fn=_stream_from([SnapshotUpdatedEvent("complete", _snap(MCP, *skills, DOC))]),
    )
    host = SheetHost(sheet)
    host.set_viewport(120, 28)
    await asyncio.sleep(0.02)

    keys = sheet.row_keys()
    assert "more_sec:skill" in keys
    assert "item:sk-05" in keys
    assert "item:sk-06" not in keys
    assert "section:doc" in keys

    # Dedicated Skills tab shows all 12 uncapped.
    host.handle_event(_key("tab"))  # MCP
    host.handle_event(_key("tab"))  # Skills
    skills_tab_keys = sheet.row_keys()
    assert "more_sec:skill" not in skills_tab_keys
    assert "item:sk-11" in skills_tab_keys

    # Back to All tab: activating more_sec:skill expands all 12 in place and anchors cursor on sk-06.
    host.handle_event(_key("shift_tab"))
    host.handle_event(_key("shift_tab"))
    while sheet.frame().rows[sheet.frame().cursor].key != "more_sec:skill":
        host.handle_event(_key("down"))
    host.handle_event(_key("enter"))
    expanded_frame = sheet.frame()
    assert "more_sec:skill" not in [r.key for r in expanded_frame.rows]
    assert expanded_frame.rows[expanded_frame.cursor].key == "item:sk-06"


@pytest.mark.asyncio
async def test_bare_discover_opens_huggingface_default_with_preset_endpoints(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent import discovery
    from fast_agent.config.discovery import DEFAULT_DISCOVERY_START_URL

    async def fake_policy(**kw: Any) -> tuple[object, None]:
        return object(), None

    monkeypatch.setattr(discovery, "build_discovery_policy", fake_policy)
    io = _IO(sheet_host=True)
    ctx = _ctx(tmp_path, io)
    await discover_handler.handle_discover_command(
        ctx, agent_name="main", argument="", authority="human_interactive"
    )
    sheet = io.sheets[0]
    assert isinstance(sheet, DiscoverySheet)
    assert sheet.scope == "site"
    assert "huggingface.co" in sheet.frame().title
    assert sheet.frame().query_label == "filter"
    keys = sheet.row_keys()
    assert f"preset:{DEFAULT_DISCOVERY_START_URL}" in keys
    assert "preset:https://developers.cloudflare.com" in keys
    assert "preset:https://ai-catalog.outshift.io/.well-known/ai-catalog.json" in keys
    assert "preset:https://agent-card.github.io/awesome-ai-catalogs/ai-catalog.json" in keys


@pytest.mark.asyncio
async def test_slash_page_starts_sheet_search_at_requested_page(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.discovery import ard

    pages: list[int] = []

    async def search(url: str, **options: Any) -> DiscoverySnapshot:
        pages.append(options["page"])
        return DiscoverySnapshot("search", url)

    monkeypatch.setattr(ard, "search_endpoint", search)
    io = _IO(sheet_host=True)
    await discover_handler.handle_discover_command(
        _ctx(tmp_path, io), agent_name="main", argument="weather --page 3"
    )
    sheet = io.sheets[0]
    assert isinstance(sheet, DiscoverySheet)
    start = sheet.initial_effect()
    assert start is not None
    await start()
    assert pages == [3]


@pytest.mark.asyncio
async def test_direct_ard_search_url_opens_in_search_mode(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent import discovery

    async def fake_policy(**kw: Any) -> tuple[object, None]:
        return object(), None

    monkeypatch.setattr(discovery, "build_discovery_policy", fake_policy)
    io = _IO(sheet_host=True)
    ctx = _ctx(tmp_path, io)
    await discover_handler.handle_discover_command(
        ctx,
        agent_name="main",
        argument="https://huggingface-hf-discover.hf.space/search",
        authority="human_interactive",
    )
    sheet = io.sheets[0]
    assert isinstance(sheet, DiscoverySheet)
    assert sheet.scope == "configured_registries"
    assert sheet.frame().query_label == "search"
    assert "ARD /search" in sheet.frame().summary


@pytest.mark.asyncio
async def test_local_filter_does_not_hijack_enter_while_dedicated_search_and_goto_work() -> None:
    from fast_agent.config.discovery import DEFAULT_DISCOVERY_PRESETS

    search_calls: list[tuple[str, str, str | None]] = []
    streamed_urls: list[str] = []

    def stream_fn(url: str):
        streamed_urls.append(url)
        if "ai-catalog" in url:
            cat_src = DiscoverySourceRef(
                kind="ai_catalog", method="direct", document_url=url, title="AI Catalog"
            )
            cat_snap = DiscoverySnapshot(
                mode="site",
                target=url,
                resources=(DOC,),
                sources=(cat_src,),
                probes=(ProbeRecord(url=url, label="AI Catalog", status="ok", item_count=1),),
            )
            return _stream_from([SnapshotUpdatedEvent("complete", cat_snap)])(url)
        return _stream_from([SnapshotUpdatedEvent("complete", _snap(SKILL))])(url)

    async def search_fn(url: str, q: str, page: int, kinds: tuple[ResourceKind, ...], token=None):
        search_calls.append((url, q, token))
        return DiscoverySnapshot(
            mode="search",
            target=url,
            query=q,
            registry_results=(MCP,),
            has_more=(page == 1),
            next_page_token="tok-p2" if page == 1 else None,
        )

    sheet = DiscoverySheet(
        target_url=SITE,
        site_registry=DiscoveryRegistryTarget(url="https://reg.other.dev/search"),
        preset_endpoints=DEFAULT_DISCOVERY_PRESETS,
        stream_site_fn=stream_fn,
        search_registry_fn=search_fn,
        load_reader_fn=lambda res: asyncio.sleep(0, result="# PDF Skill"),
        disclosed_origins={"https://reg.other.dev"},
    )
    host = SheetHost(sheet)
    host.set_viewport(120, 28)
    await asyncio.sleep(0.02)

    # 1. Local filtering on site: Enter opens the matching local skill reader, NOT external search!
    host.handle_event(TextEvent("pdf"))
    assert sheet.frame().query_label == "filter"
    host.handle_event(_key("enter"))
    await asyncio.sleep(0.02)
    assert sheet.in_reader is True
    assert search_calls == []
    host.handle_event(_key("escape"))  # close reader
    host.handle_event(_key("escape"))  # clear local filter

    # 2. Selecting ARD Search row + Enter opens dedicated ARD /search view with pageToken paging!
    while sheet.frame().rows[sheet.frame().cursor].key != "search:https://reg.other.dev/search":
        host.handle_event(_key("down"))
    host.handle_event(_key("enter"))
    assert sheet.view_depth == 2
    assert sheet.frame().query_label == "search"
    host.handle_event(TextEvent("mcp"))
    host.handle_event(_key("enter"))
    await asyncio.sleep(0.02)
    assert search_calls == [("https://reg.other.dev/search", "mcp", None)]
    while sheet.frame().rows[sheet.frame().cursor].key != "more:https://reg.other.dev/search":
        host.handle_event(_key("down"))
    host.handle_event(_key("enter"))
    await asyncio.sleep(0.02)
    assert search_calls[-1] == ("https://reg.other.dev/search", "mcp", "tok-p2")
    host.handle_event(_key("escape"))  # clear query in search view
    host.handle_event(_key("escape"))  # pop back to site view
    assert sheet.view_depth == 1

    # 3. Pressing 'g' opens go-to-url bar; typing alias 'agntcy.com' navigates to AGNTCY ai-catalog!
    host.handle_event(TextEvent("g"))
    assert sheet.frame().query_label == "go to"
    host.handle_event(TextEvent("agntcy.com"))
    host.handle_event(_key("enter"))
    await asyncio.sleep(0.02)
    assert streamed_urls[-1] == "https://ai-catalog.outshift.io/.well-known/ai-catalog.json"
    assert "mode: ai-catalog" in sheet.frame().summary


async def _goto(sheet: DiscoverySheet, url: str) -> None:
    sheet.handle(TextEvent("g"))
    assert sheet.frame().query_label == "go to"
    sheet.handle(TextEvent(url))
    await _run(sheet.handle(_key("enter")))


@pytest.mark.asyncio
async def test_goto_and_nested_catalog_resolve_their_own_registry_and_disclosure() -> None:
    site = "https://next.example"
    endpoint = f"{site}/search"
    remote = "https://third.example/search"
    catalog = _res("nested", "catalog", url="https://third.example/catalog")
    registry = _res("reg", "registry", url=endpoint, search_endpoint=True)
    # First-party relative to the linked catalog, not to the site opened with g.
    third = _res("other", "registry", url=remote, first_party=True, search_endpoint=True)
    calls = []

    async def stream(url: str):
        snap = DiscoverySnapshot("site", url, resources=(catalog,), registries=(registry,))
        yield SnapshotUpdatedEvent("complete", snap)

    async def nested(*args: Any) -> DiscoverySnapshot:
        return DiscoverySnapshot("site", "https://third.example/catalog", resources=(third,))

    async def search(url: str, query: str, *args: Any) -> DiscoverySnapshot:
        calls.append((url, query))
        return DiscoverySnapshot("search", url, registry_results=(DOC,))

    sheet = DiscoverySheet(
        target_url=SITE,
        site_registry=DiscoveryRegistryTarget(url=f"{SITE}/search", first_party=True),
        stream_site_fn=stream,
        load_nested_catalog_fn=nested,
        search_registry_fn=search,
        debounce_s=0,
    )
    await _goto(sheet, site)
    assert f"search:{endpoint}" in sheet.row_keys()
    await _run(sheet.handle(TextEvent("flux")))
    assert calls == [(endpoint, "flux")]
    sheet.handle(_key("escape"))
    await _run(sheet.handle(_key("enter")))
    assert f"search:{remote}" in sheet.row_keys()
    await _run(sheet.handle(TextEvent("rain")))
    await _run(sheet.handle(_key("enter")))
    assert "third-party" in sheet.frame().status
    assert calls == [(endpoint, "flux")]
    await _run(sheet.handle(_key("enter")))
    assert calls[-1] == (remote, "rain")
    sheet.handle(_key("escape"))
    sheet.handle(_key("escape"))
    assert f"search:{endpoint}" in sheet.row_keys()
    sheet.handle(_key("escape"))
    assert f"search:{SITE}/search" in sheet.row_keys()


@pytest.mark.asyncio
async def test_goto_private_access_is_bound_to_page_not_linked_origins(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent import discovery
    from fast_agent.discovery import ard, service
    from fast_agent.net import PrivateOriginNotice, normalize_http_origin

    initial = "https://10.0.0.1"
    next_site = "https://10.0.0.2"
    linked = "https://10.0.0.3"
    inspected = []
    requests = []

    async def inspect(url: str, allowed: object) -> PrivateOriginNotice:
        origin = normalize_http_origin(url)
        inspected.append(origin)
        return PrivateOriginNotice(origin, origin, ("10.0.0.2",))

    async def stream(url: str, **kw: Any):
        origin = normalize_http_origin(url)
        requests.append(("probe", kw["policy"].effective_private_origins()))
        doc = replace(_res("doc", "doc", url=f"{origin}/doc"), fetch_origin=origin)
        cat = replace(_res("cat", "catalog", url=f"{linked}/cat"), fetch_origin=origin)
        reg = replace(
            _res("reg", "registry", url=f"{origin}/search", search_endpoint=True),
            fetch_origin=origin,
        )
        snap = DiscoverySnapshot("site", url, resources=(doc, cat), registries=(reg,))
        yield SnapshotUpdatedEvent("complete", snap)

    async def preview(resource: DiscoveredResource, **kw: Any) -> str:
        requests.append(("preview", kw["policy"].effective_private_origins()))
        return "hello"

    async def search(url: str, **kw: Any) -> DiscoverySnapshot:
        requests.append(("search", kw["policy"].effective_private_origins()))
        return DiscoverySnapshot("search", url)

    async def nested(resource: DiscoveredResource, **kw: Any) -> DiscoverySnapshot:
        requests.append(("nested", kw["policy"].effective_private_origins()))
        return DiscoverySnapshot("site", f"{linked}/cat")

    monkeypatch.setattr(service, "inspect_private_origin", inspect)
    monkeypatch.setattr(discovery, "inspect_site_stream", stream)
    monkeypatch.setattr(discovery, "fetch_document_preview", preview)
    monkeypatch.setattr(discovery, "load_nested_catalog", nested)
    monkeypatch.setattr(ard, "search_endpoint", search)
    io = _IO(sheet_host=True)
    await discover_handler.handle_discover_command(
        _ctx(tmp_path, io), agent_name="main", argument=initial, authority="human_interactive"
    )
    sheet = io.sheets[0]
    assert isinstance(sheet, DiscoverySheet)
    await _init(sheet)
    await _goto(sheet, next_site)
    assert next_site in sheet.frame().summary and initial not in sheet.frame().summary
    assert requests[-1] == ("probe", {next_site})
    await _run(sheet.handle(TextEvent("flux")))
    assert requests[-1] == ("search", {next_site})
    sheet.handle(_key("escape"))
    await _run(sheet.handle(TextEvent("doc")))
    await _run(sheet.handle(_key("enter")))
    assert requests[-1] == ("preview", {next_site})
    sheet.handle(_key("escape"))
    sheet.handle(_key("escape"))
    await _run(sheet.handle(TextEvent("cat")))
    await _run(sheet.handle(_key("enter")))
    assert requests[-1] == ("nested", set())
    assert inspected == [initial, next_site]
    assert "private network" not in sheet.frame().summary
    sheet.handle(_key("escape"))
    assert next_site in sheet.frame().summary
    sheet.handle(_key("escape"))
    sheet.handle(_key("escape"))
    assert initial in sheet.frame().summary and next_site not in sheet.frame().summary
    await _goto(sheet, f"{linked}/search")
    assert linked in sheet.frame().summary
    sheet.handle(TextEvent("snow"))
    await _run(sheet.handle(_key("enter")))
    assert requests[-1] == ("search", {linked})


@pytest.mark.asyncio
async def test_opening_registry_hit_checks_site_and_advertiser_origins() -> None:
    site = "https://10.0.0.5"
    external = "https://partner.example"
    calls = []

    async def scoped_search(url: str, query: str, *args: Any) -> DiscoverySnapshot:
        calls.append(("scoped", url, query))
        return DiscoverySnapshot("search", url)

    async def public_search(url: str, query: str, *args: Any) -> DiscoverySnapshot:
        calls.append(("public", url, query))
        hit = replace(
            _res("linked", "registry", url=f"{site}/other/search", search_endpoint=True),
            fetch_origin=external,
            first_party=False,
        )
        return DiscoverySnapshot("search", url, registry_results=(hit,))

    sheet = DiscoverySheet(
        target_url=site,
        site_registry=DiscoveryRegistryTarget(url=f"{external}/search"),
        actions=DiscoveryActions(
            search_registry_fn=scoped_search,
            private_origin=site,
            without_grant=DiscoveryActions(search_registry_fn=public_search),
        ),
        disclosed_origins={external},
    )
    sheet.handle(TextEvent("flux"))
    await _run(sheet.handle(_key("enter")))
    assert "hit:linked" in sheet.row_keys()
    sheet._cursor_key = "hit:linked"
    await _run(sheet.handle(_key("enter")))
    assert "third-party" in sheet.frame().status
    await _run(sheet.handle(_key("enter")))
    assert calls == [
        ("public", f"{external}/search", "flux"),
        ("public", f"{site}/other/search", "flux"),
    ]


@pytest.mark.asyncio
async def test_partner_registry_hit_does_not_become_live_on_drill_in() -> None:
    partner = "https://partner.example"
    calls = []

    async def search(url: str, query: str, *args: Any) -> DiscoverySnapshot:
        calls.append((url, query))
        # First-party to the querying registry, but not to the original site.
        hit = replace(
            _res("linked", "registry", url=f"{partner}/other/search", search_endpoint=True),
            fetch_origin=partner,
        )
        return DiscoverySnapshot("search", url, registry_results=(hit,))

    sheet = DiscoverySheet(
        target_url=SITE,
        site_registry=DiscoveryRegistryTarget(url=f"{partner}/search"),
        search_registry_fn=search,
        disclosed_origins={partner},
        debounce_s=0,
    )
    sheet.handle(TextEvent("flux"))
    await _run(sheet.handle(_key("enter")))
    sheet._cursor_key = "hit:linked"
    await _run(sheet.handle(_key("enter")))
    assert sheet.frame().query_label == "search"
    assert calls[-1] == (f"{partner}/other/search", "flux")
    await _run(sheet.handle(TextEvent("x")))
    assert calls[-1] == (f"{partner}/other/search", "flux")


@pytest.mark.asyncio
async def test_edit_cancels_loading_on_explicit_registry_page() -> None:
    started = asyncio.Event()
    endpoint = "https://partner.example/search"

    async def search(url: str, query: str, page: int, *args: Any) -> DiscoverySnapshot:
        if page == 2:
            started.set()
            await asyncio.Event().wait()
        return DiscoverySnapshot("search", url, registry_results=(DOC,), has_more=True)

    sheet = DiscoverySheet(
        target_url=SITE, stream_site_fn=_stream_from([]), search_registry_fn=search
    )
    await _goto(sheet, endpoint)
    sheet.handle(TextEvent("flux"))
    await _run(sheet.handle(_key("enter")))
    sheet._cursor_key = f"more:{endpoint}"
    async with asyncio.timeout(3):
        task = asyncio.create_task(_run(sheet.handle(_key("enter"))))
        await started.wait()
        assert f"more:{endpoint}" not in sheet.row_keys()
        sheet.handle(TextEvent("x"))
        with pytest.raises(asyncio.CancelledError):
            await task
    assert f"more:{endpoint}" in sheet.row_keys()
