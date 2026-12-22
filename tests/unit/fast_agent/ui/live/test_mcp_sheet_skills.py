"""Behaviour of the read-only skills tab in the ``/mcp`` server inspector."""

from __future__ import annotations

import asyncio
from hashlib import sha256
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import ReadResourceResult, ServerCapabilities, TextResourceContents

from fast_agent.mcp.aggregator_status import ServerStatus
from fast_agent.mcp.skills_extension import (
    SKILLS_EXTENSION,
    GetSkillResult,
    ListSkillsResult,
    SkillEntry,
    SkillResource,
)
from fast_agent.skills.mcp_registry import (
    McpRegistrySkill,
    McpSkillRegistry,
    scan_mcp_skill_registry,
)
from fast_agent.skills.mcp_runtime import McpSkillListSkillsResult, McpSkillRuntimeManager
from fast_agent.ui.live.command_io import LiveCommandIO, dispatch_live_slash_command
from fast_agent.ui.live.picker_sheets import McpServerSheet
from fast_agent.ui.live.sheet_host import KeyEvent, SheetHost, TextEvent
from fast_agent.ui.sheet_hints import format_hints_plain

if TYPE_CHECKING:
    from fast_agent.ui.live.sheet_host import InputEvent, SheetFrame

CAPABILITIES = ServerCapabilities.model_validate(
    {"resources": {}, "extensions": {SKILLS_EXTENSION: {}}}
)


def _status(name: str, *, skills: bool = True) -> ServerStatus:
    return ServerStatus(server_name=name, is_connected=True, mcp_skills_enabled=skills)


def _skill(server: str, name: str) -> McpRegistrySkill:
    # Every server uses the same URIs, so only server scoping keeps them apart.
    return McpRegistrySkill(
        name=name,
        description=f"{name} from {server}",
        uri=f"skill://acme/{name}/SKILL.md",
        server_name=server,
    )


def _listing(server: str, *names: str, list_failed: bool = False) -> McpSkillListSkillsResult:
    return McpSkillListSkillsResult(
        server_key=server,
        server_display_name=server,
        directory_read=False,
        skills=tuple(_skill(server, name) for name in names),
        list_failed=list_failed,
    )


def _labels(frame: SheetFrame) -> list[str]:
    return [row.label for row in frame.rows]


def _tab_badge(frame: SheetFrame) -> str:
    return next(tab.badge for tab in frame.tabs if tab.key == "skills")


def _detail_text(frame: SheetFrame) -> str:
    assert frame.detail is not None
    return "\n".join(line.plain for line in frame.detail.lines)


async def _press(sheet: McpServerSheet, event: InputEvent) -> None:
    step = sheet.handle(event)
    assert step is not None and not step.done
    if step.effect is not None:
        await step.effect()


async def _open_skills(sheet: McpServerSheet) -> None:
    await _press(sheet, KeyEvent("enter"))
    await _press(sheet, KeyEvent("shift_tab"))  # skills is the last tab
    frame = sheet.frame()
    assert frame.tabs[frame.active_tab].key == "skills"


@pytest.mark.asyncio
async def test_late_listing_stays_with_its_own_server() -> None:
    release = asyncio.Event()

    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        if srv == "slow":
            await release.wait()
            return _listing("slow", "slow-one", "slow-two")
        return _listing("fast", "fast-one")

    sheet = McpServerSheet(
        {"slow": _status("slow"), "fast": _status("fast")}, list_skills=list_skills
    )
    sheet.handle(KeyEvent("enter"))
    step = sheet.handle(KeyEvent("shift_tab"))
    assert step and step.effect
    slow_load = asyncio.ensure_future(step.effect())
    await asyncio.sleep(0)
    assert sheet.frame().empty_message == "loading…"

    await _press(sheet, TextEvent("]"))
    assert _labels(sheet.frame()) == ["fast-one"]
    release.set()
    await slow_load
    frame = sheet.frame()
    assert _labels(frame) == ["fast-one"]
    assert _tab_badge(frame) == "1"

    await _press(sheet, TextEvent("["))
    frame = sheet.frame()
    assert _labels(frame) == ["slow-one", "slow-two"]
    assert _tab_badge(frame) == "2"


@pytest.mark.asyncio
async def test_late_preview_is_not_shown_for_same_uri_on_another_server() -> None:
    release = asyncio.Event()

    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        return _listing(srv, "shared")

    async def preview(srv: str, _uri: str) -> str:
        if srv == "one":
            await release.wait()
        return f"body from {srv}"

    sheet = McpServerSheet(
        {"one": _status("one"), "two": _status("two")},
        list_skills=list_skills,
        preview_skill=preview,
    )
    await _open_skills(sheet)
    step = sheet.handle(KeyEvent("f1"))
    assert step and step.effect
    slow_preview = asyncio.ensure_future(step.effect())
    await asyncio.sleep(0)
    assert "loading" in _detail_text(sheet.frame())

    await _press(sheet, TextEvent("]"))
    release.set()
    await slow_preview
    assert sheet.frame().detail is None
    await _press(sheet, KeyEvent("f1"))
    assert _detail_text(sheet.frame()) == "body from two"


@pytest.mark.asyncio
async def test_refresh_discards_the_older_load() -> None:
    release = asyncio.Event()
    refreshes: list[bool] = []

    async def list_skills(srv: str, refresh: bool) -> McpSkillListSkillsResult:
        refreshes.append(refresh)
        if not refresh:
            await release.wait()
            return _listing(srv, "old")
        return _listing(srv, "new")

    sheet = McpServerSheet({"one": _status("one")}, list_skills=list_skills)
    sheet.handle(KeyEvent("enter"))
    step = sheet.handle(KeyEvent("shift_tab"))
    assert step and step.effect
    old_load = asyncio.ensure_future(step.effect())
    await asyncio.sleep(0)
    await _press(sheet, KeyEvent("ctrl_r"))
    release.set()
    await old_load
    assert _labels(sheet.frame()) == ["new"]
    assert refreshes == [False, True]


@pytest.mark.asyncio
async def test_reconnect_reloads_the_visible_list() -> None:
    names = ["before"]

    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        return _listing(srv, *names)

    async def reconnect(_srv: str) -> None:
        names[:] = ["after"]

    sheet = McpServerSheet(
        {"one": _status("one")}, list_skills=list_skills, reconnect_server=reconnect
    )
    await _open_skills(sheet)
    await _press(sheet, TextEvent("r"))
    assert _labels(sheet.frame()) == ["after"]


@pytest.mark.asyncio
async def test_failed_listing_is_distinct_from_an_empty_one() -> None:
    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        if srv == "broken":
            raise RuntimeError("connection lost")
        if srv == "stale":
            return _listing(srv, "kept", list_failed=True)
        return _listing(srv, list_failed=srv == "failed")

    sheet = McpServerSheet(
        {name: _status(name) for name in ("empty", "failed", "broken", "stale")},
        list_skills=list_skills,
    )
    await _open_skills(sheet)
    assert (sheet.frame().empty_message, _tab_badge(sheet.frame())) == ("no skills", "0")

    await _press(sheet, TextEvent("]"))
    assert "failed to list" in sheet.frame().empty_message
    assert _tab_badge(sheet.frame()) == ""

    await _press(sheet, TextEvent("]"))
    assert "connection lost" in sheet.frame().empty_message

    await _press(sheet, TextEvent("]"))
    frame = sheet.frame()
    assert _labels(frame) == ["kept"]
    assert "failed to list" in frame.status and frame.status_kind == "warning"


@pytest.mark.asyncio
async def test_preview_toggles_and_retries_after_an_error() -> None:
    calls: list[str] = []

    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        return _listing(srv, "alpha", "beta")

    async def preview(_srv: str, uri: str) -> str:
        calls.append(uri)
        if len(calls) == 1:
            raise RuntimeError("digest mismatch")
        return "# Alpha\x1b[31m"

    sheet = McpServerSheet({"one": _status("one")}, list_skills=list_skills, preview_skill=preview)
    await _open_skills(sheet)
    hints = format_hints_plain(sheet.frame().hints)
    assert "enter preview" in hints and "s /skills" in hints
    assert "[ ]" not in hints

    await _press(sheet, KeyEvent("enter"))
    assert "digest mismatch" in _detail_text(sheet.frame())
    await _press(sheet, KeyEvent("enter"))
    assert sheet.frame().detail is None

    await _press(sheet, KeyEvent("enter"))
    assert _detail_text(sheet.frame()) == "# Alpha"
    assert "enter hide" in format_hints_plain(sheet.frame().hints)

    await _press(sheet, KeyEvent("down"))
    assert sheet.frame().detail is None
    await _press(sheet, KeyEvent("up"))
    await _press(sheet, KeyEvent("f1"))
    await _press(sheet, KeyEvent("f1"))
    assert _detail_text(sheet.frame()) == "# Alpha"

    step = sheet.handle(TextEvent("s"))
    assert step and step.result == "/skills available --registry one"


class _Aggregator:
    """In-memory MCP server behind the real skills runtime."""

    def __init__(self) -> None:
        self.server_names = ["docs"]
        self.body = "---\nname: notes\ndescription: Take notes\n---\n# Notes\n"
        self.uri = "skill://acme/notes/SKILL.md"
        self.fail_listing = False
        self.reads = 0
        self._mcp_skill_registries: dict[str, McpSkillRegistry] = {}
        self.mcp_skills = McpSkillRuntimeManager(self)

    def _resolve_server_key(self, server_name: str) -> str:
        return server_name

    def server_display_name(self, server_name: str) -> str:
        return server_name

    def cached_capabilities(self, server_name: str) -> ServerCapabilities | None:
        del server_name
        return CAPABILITIES

    async def get_capabilities(self, server_name: str) -> ServerCapabilities | None:
        return self.cached_capabilities(server_name)

    def skills_capable_servers(self) -> frozenset[str]:
        return frozenset(self.server_names)

    async def _scan_mcp_skill_registry(
        self, server_name: str, *, cache_mode: str = "use"
    ) -> McpSkillRegistry | None:
        del cache_mode
        return await scan_mcp_skill_registry(self, server_name)

    def _entry(self) -> SkillEntry:
        data = self.body.encode()
        resource = SkillResource(
            uri=self.uri, digest=f"sha256:{sha256(data).hexdigest()}", size=len(data)
        )
        return SkillEntry(
            uri=self.uri,
            frontmatter={"name": "notes", "description": "Take notes"},
            resources=[resource],
        )

    async def list_skills(self, server_name: str, cursor: str | None) -> ListSkillsResult:
        del server_name, cursor
        if self.fail_listing:
            raise RuntimeError("boom")
        return ListSkillsResult(skills=[self._entry()])

    async def get_skill(self, uri: str, server_name: str) -> GetSkillResult:
        del uri, server_name
        return GetSkillResult(skill=self._entry())

    async def get_resource(
        self, resource_uri: str, server_name: str | None = None, *, cache_mode: str = "use"
    ) -> ReadResourceResult:
        del server_name, cache_mode
        self.reads += 1
        return ReadResourceResult(
            contents=[
                TextResourceContents(uri=resource_uri, mime_type="text/markdown", text=self.body)
            ]
        )

    async def read_directory(
        self, uri: str, *, server_name: str | None = None, cursor: str | None = None
    ) -> Any:
        raise AssertionError("the skills tab must not browse files")


async def _open_mcp(
    aggregator: _Aggregator, *, mcp_skills: bool = True, server_skills: bool = True
) -> McpServerSheet:
    async def get_server_status() -> dict[str, ServerStatus]:
        return {"docs": _status("docs", skills=server_skills)}

    agent = SimpleNamespace(
        name="dev",
        aggregator=aggregator,
        config=SimpleNamespace(mcp_skills=mcp_skills),
        get_server_status=get_server_status,
    )
    provider: Any = SimpleNamespace(_agent=lambda _name: agent, visible_agent_names=lambda: ["dev"])
    opened: list[McpServerSheet] = []

    async def run_sheet(sheet: Any) -> None:
        opened.append(sheet)

    await dispatch_live_slash_command(
        "/mcp",
        prompt_provider=provider,
        current_agent="dev",
        available_agents=["dev"],
        io=LiveCommandIO(run_sheet_callback=run_sheet, agent_name="dev"),
        is_turn_active=False,
    )
    assert isinstance(opened[0], McpServerSheet)
    return opened[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mcp_skills", "server_skills", "shown"),
    [(True, True, True), (False, True, False), (True, False, False)],
)
async def test_tab_requires_server_support_and_agent_opt_in(
    mcp_skills: bool, server_skills: bool, shown: bool
) -> None:
    sheet = await _open_mcp(_Aggregator(), mcp_skills=mcp_skills, server_skills=server_skills)
    sheet.handle(KeyEvent("enter"))
    assert ("skills" in {tab.key for tab in sheet.frame().tabs}) is shown


@pytest.mark.asyncio
async def test_wired_preview_does_not_activate_the_skill() -> None:
    aggregator = _Aggregator()
    sheet = await _open_mcp(aggregator)
    await _open_skills(sheet)
    row = sheet.frame().rows[0]
    assert (row.label, row.meta, row.trail) == ("notes", "Take notes", "")
    assert aggregator.reads == 0

    await _press(sheet, KeyEvent("f1"))
    assert "# Notes" in _detail_text(sheet.frame())
    assert aggregator.mcp_skills.active_mcp_skills() == ()
    assert sheet.frame().rows[0].trail == ""

    # The mark follows the model's own reads while the sheet stays open.
    await aggregator.mcp_skills.read_skill_or_file("docs", uri=aggregator.uri)
    assert sheet.frame().rows[0].trail == "active"


@pytest.mark.asyncio
async def test_wired_refresh_failure_keeps_and_flags_the_previous_list() -> None:
    aggregator = _Aggregator()
    sheet = await _open_mcp(aggregator)
    await _open_skills(sheet)
    assert sheet.frame().status == ""

    aggregator.fail_listing = True
    await _press(sheet, KeyEvent("ctrl_r"))
    frame = sheet.frame()
    assert _labels(frame) == ["notes"]
    assert "failed to list" in frame.status

    aggregator.fail_listing = False
    await _press(sheet, KeyEvent("ctrl_r"))
    assert sheet.frame().status == ""


@pytest.mark.asyncio
async def test_wired_initial_listing_failure_is_reported() -> None:
    aggregator = _Aggregator()
    aggregator.fail_listing = True
    sheet = await _open_mcp(aggregator)
    await _open_skills(sheet)
    assert "failed to list" in sheet.frame().empty_message


class _SlowAggregator(_Aggregator):
    """Holds the next response of one kind until released, keeping its old content."""

    def __init__(self) -> None:
        super().__init__()
        self.hold = ""
        self.release = asyncio.Event()

    async def _held(self, kind: str) -> None:
        if self.hold == kind:
            self.hold = ""
            await self.release.wait()

    async def list_skills(self, server_name: str, cursor: str | None) -> ListSkillsResult:
        result = await super().list_skills(server_name, cursor)
        await self._held("list")
        return result

    async def get_resource(
        self, resource_uri: str, server_name: str | None = None, *, cache_mode: str = "use"
    ) -> ReadResourceResult:
        result = await super().get_resource(resource_uri, server_name, cache_mode=cache_mode)
        await self._held("read")
        return result


def _revise(aggregator: _Aggregator) -> None:
    aggregator.body = aggregator.body.replace("# Notes", "# Revised")


@pytest.mark.asyncio
async def test_preview_fetched_before_a_refresh_is_not_cached() -> None:
    aggregator = _SlowAggregator()
    runtime = aggregator.mcp_skills
    await runtime.list_skills("docs")
    aggregator.hold = "read"
    late = asyncio.ensure_future(runtime.preview_skill_markdown("docs", aggregator.uri))
    await asyncio.sleep(0)

    _revise(aggregator)
    runtime.mark_stale("docs")
    await runtime.list_skills("docs")
    aggregator.release.set()
    assert "# Notes" in await late

    assert "# Revised" in await runtime.preview_skill_markdown("docs", aggregator.uri)


@pytest.mark.asyncio
async def test_listing_fetched_before_a_refresh_does_not_replace_the_newer_one() -> None:
    aggregator = _SlowAggregator()
    runtime = aggregator.mcp_skills
    aggregator.hold = "list"
    late = asyncio.ensure_future(runtime.list_skills("docs"))
    await asyncio.sleep(0)

    _revise(aggregator)
    runtime.mark_stale("docs")
    newer = asyncio.ensure_future(runtime.list_skills("docs"))
    await asyncio.sleep(0)
    aggregator.release.set()
    await late

    assert (await runtime.list_skills("docs")).skills == (await newer).skills
    assert "# Revised" in await runtime.preview_skill_markdown("docs", aggregator.uri)


@pytest.mark.asyncio
async def test_reopened_preview_follows_the_runtime_across_refresh_and_clear() -> None:
    aggregator = _Aggregator()
    runtime = aggregator.mcp_skills
    sheet = await _open_mcp(aggregator)
    await _open_skills(sheet)
    await runtime.read_skill_or_file("docs", uri=aggregator.uri)

    # A refresh leaves the loaded skill's text alone; clearing the conversation drops it.
    _revise(aggregator)
    runtime.mark_stale("docs")
    await runtime.list_skills("docs")
    await _press(sheet, KeyEvent("enter"))
    assert "# Notes" in _detail_text(sheet.frame())

    await _press(sheet, KeyEvent("enter"))
    runtime.clear_active_windows()
    await _press(sheet, KeyEvent("enter"))
    assert "# Revised" in _detail_text(sheet.frame())


@pytest.mark.asyncio
async def test_padded_server_name_is_not_resolved_to_its_trimmed_neighbour() -> None:
    aggregator = _Aggregator()
    aggregator.server_names = ["docs", " docs"]

    result = await aggregator.mcp_skills.list_skills(" docs")

    assert result.server_key == " docs"


@pytest.mark.asyncio
@pytest.mark.parametrize("body", ["\n" * 100_000, "x" * 100_000])
async def test_huge_preview_is_truncated(body: str) -> None:
    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        return _listing(srv, "big")

    async def preview(_srv: str, _uri: str) -> str:
        return body

    sheet = McpServerSheet({"one": _status("one")}, list_skills=list_skills, preview_skill=preview)
    await _open_skills(sheet)
    await _press(sheet, KeyEvent("enter"))
    frame = sheet.frame()
    assert frame.detail is not None
    assert len(frame.detail.lines) <= 1_100
    assert "truncated" in frame.detail.lines[-1].plain


@pytest.mark.asyncio
async def test_closing_the_compact_preview_lets_enter_retry() -> None:
    calls = 0

    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        return _listing(srv, "alpha")

    async def preview(_srv: str, _uri: str) -> str:
        nonlocal calls
        calls += 1
        raise RuntimeError("nope")

    sheet = McpServerSheet({"one": _status("one")}, list_skills=list_skills, preview_skill=preview)
    await _open_skills(sheet)
    host = SheetHost(sheet)
    host.set_viewport(42, 16)

    async def key(name: str) -> None:
        host.frame()
        assert host.handle_event(KeyEvent(name))
        await asyncio.sleep(0)

    await key("enter")
    await key("escape")
    assert "enter hide" not in format_hints_plain(host.frame().hints)
    await key("enter")
    assert calls == 2


@pytest.mark.asyncio
async def test_invalidation_during_the_first_scan_keeps_the_result() -> None:
    aggregator = _SlowAggregator()
    runtime = aggregator.mcp_skills
    aggregator.hold = "list"
    scan = asyncio.ensure_future(runtime.list_skills("docs"))
    await asyncio.sleep(0)

    runtime.mark_stale("docs")
    aggregator.release.set()
    result = await scan

    assert [skill.name for skill in result.skills] == ["notes"]
    assert not result.list_failed


@pytest.mark.asyncio
async def test_drifted_preview_does_not_revoke_the_loaded_skill() -> None:
    aggregator = _Aggregator()
    runtime = aggregator.mcp_skills
    await runtime.read_skill_or_file("docs", uri=aggregator.uri)

    async def get_resource(
        resource_uri: str, server_name: str | None = None, *, cache_mode: str = "use"
    ) -> ReadResourceResult:
        del server_name, cache_mode
        return ReadResourceResult(
            contents=[TextResourceContents(uri=resource_uri, text="tampered")]
        )

    aggregator.get_resource = get_resource  # type: ignore[method-assign]
    # Force the preview back to the server.
    runtime._cached_skill_md.clear()
    runtime._verified_bytes.clear()
    with pytest.raises(RuntimeError, match="does not match its listing"):
        await runtime.preview_skill_markdown("docs", aggregator.uri)

    assert runtime.is_skill_active("docs", aggregator.uri)


@pytest.mark.asyncio
async def test_clearing_forgets_a_manifest_loaded_before_any_listing() -> None:
    aggregator = _Aggregator()
    runtime = aggregator.mcp_skills
    await runtime.read_skill_or_file("docs", uri=aggregator.uri)
    _revise(aggregator)
    runtime.mark_stale("docs")
    await runtime.list_skills("docs")

    runtime.clear_active_windows()

    assert "# Revised" in await runtime.preview_skill_markdown("docs", aggregator.uri)


@pytest.mark.asyncio
async def test_reopening_a_pending_preview_ignores_the_older_response() -> None:
    release = asyncio.Event()
    bodies = ["old", "new"]

    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        return _listing(srv, "alpha")

    async def preview(_srv: str, _uri: str) -> str:
        body = bodies.pop(0)
        if body == "old":
            await release.wait()
        return body

    sheet = McpServerSheet({"one": _status("one")}, list_skills=list_skills, preview_skill=preview)
    await _open_skills(sheet)
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.effect
    pending = asyncio.ensure_future(step.effect())
    await asyncio.sleep(0)
    await _press(sheet, KeyEvent("enter"))
    await _press(sheet, KeyEvent("enter"))
    release.set()
    await pending

    assert _detail_text(sheet.frame()) == "new"


@pytest.mark.asyncio
async def test_preview_errors_are_bounded_too() -> None:
    async def list_skills(srv: str, _refresh: bool) -> McpSkillListSkillsResult:
        return _listing(srv, "alpha")

    async def preview(_srv: str, _uri: str) -> str:
        raise RuntimeError("\r" * 100_000)

    sheet = McpServerSheet({"one": _status("one")}, list_skills=list_skills, preview_skill=preview)
    await _open_skills(sheet)
    await _press(sheet, KeyEvent("enter"))
    frame = sheet.frame()
    assert frame.detail is not None
    assert len(frame.detail.lines) <= 1_100


@pytest.mark.asyncio
async def test_detached_server_is_not_resolved_to_a_trimmed_neighbour() -> None:
    aggregator = _Aggregator()
    sheet = await _open_mcp(aggregator)
    assert sheet._preview_skill is not None

    with pytest.raises(RuntimeError, match="not attached"):
        await sheet._preview_skill(" docs", aggregator.uri)
    assert aggregator.reads == 0


@pytest.mark.asyncio
async def test_older_preview_does_not_replace_a_newer_ones_cached_text() -> None:
    aggregator = _SlowAggregator()
    runtime = aggregator.mcp_skills
    await runtime.list_skills("docs")
    aggregator.hold = "read"
    older = asyncio.ensure_future(runtime.preview_skill_markdown("docs", aggregator.uri))
    await asyncio.sleep(0)

    # Same registry generation: only the content behind the newer request differs.
    _revise(aggregator)
    runtime._entries_by_uri.clear()
    runtime._aggregator._mcp_skill_registries.clear()
    newer = await runtime.preview_skill_markdown("docs", aggregator.uri)
    aggregator.release.set()
    await older

    assert "# Revised" in newer
    assert runtime.cached_skill_markdown("docs", aggregator.uri) == newer


@pytest.mark.asyncio
@pytest.mark.parametrize("reattach", [False, True])
async def test_listing_for_a_detached_server_is_dropped(reattach: bool) -> None:
    aggregator = _SlowAggregator()
    runtime = aggregator.mcp_skills
    aggregator.hold = "list"
    scanning = asyncio.ensure_future(runtime.ensure_fresh_registries("docs"))
    queued = asyncio.ensure_future(runtime.ensure_fresh_registries("docs"))
    await asyncio.sleep(0)

    runtime.clear_server("docs")
    if not reattach:
        aggregator.server_names = []
    aggregator.release.set()
    await asyncio.gather(scanning, queued)

    assert aggregator._mcp_skill_registries == {}
