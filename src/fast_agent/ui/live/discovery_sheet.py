"""Native live ``/discover`` storefront sheet.

One query box, one scope chip and one kind strip:

* **scope** (``ctrl+t``): the inspected site storefront, its advertised/configured registry,
  or the globally configured registries;
* **kind** (``tab`` / ``shift+tab``): All · MCP · Skills · Agents · Docs · Catalogs;
* **query**: filters advertised site items locally (no network) and searches the active
  registry — as-you-type for a same-site registry, on ``Enter`` (with a once-per-origin
  disclosure) for third-party ones.

Site probes stream in through an injected async factory so the sheet opens before the
first network byte and late rows never move the highlighted row (the cursor is anchored by
row key). Connect and install complete in place; only composer hand-offs close the sheet.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import textwrap
from dataclasses import dataclass, field
from http.client import HTTPConnection
from typing import TYPE_CHECKING, Literal
from urllib.parse import urlsplit, urlunsplit

from rich.text import Text

from fast_agent.commands.renderers.discover_markdown import (
    DISCOVERY_SECTIONS,
    auth_words,
    clean_text,
    is_mcp_card,
    party_words,
    provenance_words,
    resource_endpoint_url,
    safe_command_url,
    section_for_kind,
    url_host,
)
from fast_agent.config.discovery import (
    DiscoveryEndpointPreset,
    normalize_discovery_url,
    normalize_registry_search_url,
)
from fast_agent.discovery.models import kind_badge_label
from fast_agent.discovery.parsers import normalized_url
from fast_agent.mcp.oauth_callback_parse import (
    callback_uri_matches_expected,
    extract_oauth_callback_params,
    parse_safe_http_url,
)
from fast_agent.net import normalize_http_origin
from fast_agent.ui.live.clipboard import copy_text_pure, copy_text_with_fallback_file
from fast_agent.ui.live.markdown import _wrap_cell_text
from fast_agent.ui.live.sheet_host import (
    FilterListNav,
    FilterListNavMixin,
    InputEvent,
    KeyEvent,
    PasteEvent,
    SheetDetail,
    SheetFrame,
    SheetHint,
    SheetRow,
    SheetStep,
    SheetTab,
    TextEvent,
    apply_single_line_edit_key,
    compact_viewport,
    detail_scroll_delta,
    step_tab_index,
    terminal_url_link,
)
from fast_agent.ui.live.styles import (
    make_link_style,
    resolve_glyph_set,
    resolve_style,
    sanitize_display_text,
)
from fast_agent.ui.sheet_hints import (
    PRIO_NAV,
    action_hint,
    enter_hint,
    esc_hint,
    esc_step_hint,
    move_hint,
    scroll_hint,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence

    from fast_agent.discovery.models import (
        DiscoveredResource,
        DiscoveryScopeMode,
        DiscoverySnapshot,
        ResourceKind,
        SiteStreamEvent,
    )
    from fast_agent.mcp.oauth_callback_parse import SafeHttpUrlInfo
    from fast_agent.ui.live.styles import GlyphSet

type LiveSearchMode = Literal["same-site", "explicit", "off"]
type SiteStreamFactory = Callable[[str], AsyncIterator[SiteStreamEvent]]
type RegistrySearchFn = Callable[..., Awaitable[DiscoverySnapshot]]
type NestedCatalogFn = Callable[
    [DiscoveredResource, int, frozenset[str]], Awaitable[DiscoverySnapshot]
]
type ResourceTextFn = Callable[[DiscoveredResource], Awaitable[str]]
type ConnectMcpFn = Callable[..., Awaitable[DiscoveryActionOutcome]]
type InstallSkillFn = Callable[[DiscoveredResource], Awaitable[DiscoveryActionOutcome]]
type ResourcePredicate = Callable[[DiscoveredResource], bool]

MAX_CATALOG_DEPTH = 4
SEARCH_DEBOUNCE_S = 0.35
MIN_LIVE_QUERY_CHARS = 2
_LIST_PAGE_STEP = 8
_DETAIL_SCROLL_STEP = 3
_DETAIL_PAGE_SCROLL = 10
_INLINE_CARD_PREFILL_LIMIT = 4096
_ALL_TAB_SECTION_PREVIEW = 6
_ALL_TAB_SECTION_CAP_THRESHOLD = 8

_KIND_TABS: tuple[tuple[str, str, tuple[ResourceKind, ...]], ...] = (
    ("all", "All", ()),
    ("mcp", "MCP", ("mcp",)),
    ("skill", "Skills", ("skill",)),
    ("a2a", "Agents", ("a2a",)),
    ("doc", "Docs", ("doc",)),
    ("catalog", "Catalogs", ("catalog",)),
)
_READER_KINDS = frozenset({"mcp", "skill", "doc", "a2a", "plugin"})
_MUTATION_GUARD_MESSAGE = "wait for active turn to finish before connecting or installing"


@dataclass(frozen=True, slots=True)
class DiscoverySheetResult:
    """Follow-up returned when ``DiscoverySheet`` closes."""

    buffer_prefill: str | None = None
    message: str | None = None
    open_mcp_inspector: bool = False
    connected_servers: tuple[str, ...] = ()
    installed_skills: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class DiscoveryActionOutcome:
    """Result of an in-place connect or install performed by a runtime callback."""

    ok: bool
    message: str = ""
    name: str | None = None
    tool_count: int | None = None


@dataclass(slots=True)
class DiscoveryConnectReporter:
    """Live progress and OAuth authorization callbacks passed to ``connect_mcp_fn``."""

    on_status: Callable[[str], None]
    on_oauth_url: Callable[[str], None]
    on_callback_wait: Callable[[str | None], None]
    on_oauth_status: Callable[[Literal["callback_received", "wait_end", "oauth_error"]], None]


@dataclass(slots=True)
class _PendingConnect:
    resource_id: str
    name: str
    status: str = ""
    oauth_started: bool = False
    auth_link: SafeHttpUrlInfo | None = None
    callback_uri: str | None = None
    delivering_callback: bool = False
    task: asyncio.Task[None] | None = None


@dataclass(frozen=True, slots=True)
class DiscoveryRegistryTarget:
    """A registry search endpoint the sheet may query, with its trust labels."""

    url: str
    label: str = ""
    first_party: bool = False
    configured_not_advertised: bool = False
    user_configured: bool = False
    advertised_by: str | None = None

    @property
    def host(self) -> str:
        return url_host(self.url)

    @property
    def display(self) -> str:
        return self.label or self.host or self.url


@dataclass(slots=True)
class DiscoveryActions:
    """Network callbacks bound to a single inspection's authority."""

    stream_site_fn: SiteStreamFactory | None = None
    search_registry_fn: RegistrySearchFn | None = None
    load_nested_catalog_fn: NestedCatalogFn | None = None
    load_reader_fn: ResourceTextFn | None = None
    fetch_doc_fn: ResourceTextFn | None = None
    connect_mcp_fn: ConnectMcpFn | None = None
    use_skill_fn: ResourceTextFn | None = None
    install_skill_fn: InstallSkillFn | None = None
    private_notice: str | None = None
    private_origin: str | None = None
    without_grant: DiscoveryActions | None = None

    def for_url(self, url: str) -> DiscoveryActions:
        if self.without_grant is not None and _origin_of(url) != self.private_origin:
            return self.without_grant
        return self

    def for_registry(self, target: DiscoveryRegistryTarget) -> DiscoveryActions:
        # An external registry cannot confer the site's private-origin grant
        # by returning a link back to the site.
        actions = self.for_url(target.advertised_by) if target.advertised_by else self
        return actions.for_url(target.url)


@dataclass(slots=True)
class _RegistrySearch:
    target: DiscoveryRegistryTarget
    query: str = ""
    page: int = 1
    results: list[DiscoveredResource] = field(default_factory=list)
    referrals: list[DiscoveredResource] = field(default_factory=list)
    has_more: bool = False
    next_page_token: str | None = None
    loading: bool = False
    error: str = ""
    searched: bool = False


@dataclass(slots=True)
class _Page:
    kind: Literal["site", "catalog", "registry", "referrals"]
    label: str
    actions: DiscoveryActions
    searches: dict[DiscoveryRegistryTarget, _RegistrySearch] = field(default_factory=dict)
    url: str | None = None
    snapshot: DiscoverySnapshot | None = None
    loading: bool = False
    error: str = ""
    depth: int = 0
    site_origin: str = ""
    registry: _RegistrySearch | None = None
    referrals: tuple[DiscoveredResource, ...] = ()
    saved_query: str = ""
    saved_cursor_key: str | None = None
    folded: set[str] = field(default_factory=lambda: {"section:probes"})
    unfolded_cards: set[str] = field(default_factory=set)
    expanded_sections: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _Reader:
    title: str
    meta: str
    text: str
    copy_text: str
    copy_label: str
    scroll: int = 0


@dataclass(slots=True)
class _UrlEdit:
    resource: DiscoveredResource
    original_url: str
    buf: str
    caret: int


@dataclass(slots=True)
class _GoToUrl:
    buf: str = ""
    caret: int = 0


@dataclass(frozen=True, slots=True)
class _PendingDisclosure:
    search_key: str
    query: str
    page: int


type _NodeRole = Literal[
    "section",
    "item",
    "preset",
    "more_sec",
    "search",
    "hit",
    "more",
    "referrals",
    "probe",
    "diag",
    "footer",
]


@dataclass(frozen=True, slots=True)
class _Node:
    key: str
    role: _NodeRole
    label: str
    resource: DiscoveredResource | None = None
    preset: DiscoveryEndpointPreset | None = None
    meta: str = ""
    count: int = 0
    dim: bool = False
    section: str = ""
    depth: int = 1
    fold_key: str = ""
    folded_state: bool | None = None
    child_count: int = 0
    parent_key: str = ""
    children: tuple[DiscoveredResource, ...] = ()

    @property
    def selectable(self) -> bool:
        return self.role in ("item", "hit", "preset")


def _origin_of(url: str | None) -> str:
    if not url:
        return ""
    try:
        return normalize_http_origin(url)
    except ValueError:
        # Editing a URL involves transient values like "https://[".
        return ""


def _digest_short(resource: DiscoveredResource) -> str:
    if resource.digest_state == "verified":
        return "digest ✓"
    if resource.digest_state == "present":
        return "digest declared"
    if resource.digest_state == "invalid":
        return "digest ✗"
    return "no digest"


def _row_digest_short(resource: DiscoveredResource) -> str:
    if resource.digest_state == "verified":
        return "digest ✓"
    if resource.digest_state == "present":
        alg = (resource.artifact.digest or "").partition(":")[0]
        return alg if alg in ("sha256", "sha384", "sha512") else "digest"
    if resource.digest_state == "invalid":
        return "digest ✗"
    if resource.kind in ("skill", "plugin"):
        return "no digest"
    return ""


def _shows_digest(resource: DiscoveredResource) -> bool:
    return bool(_row_digest_short(resource))


def _registry_target_from_resource(
    resource: DiscoveredResource, site_origin: str
) -> DiscoveryRegistryTarget | None:
    url = resource.resolved_registry_search_url
    if not resource.is_actionable or not url:
        return None
    return DiscoveryRegistryTarget(
        url=url,
        label=clean_text(resource.name) or url_host(url),
        # First-party to a linked catalog/registry need not be first-party to
        # the site the user chose to send live queries to.
        first_party=resource.first_party and _origin_of(url) == site_origin,
        advertised_by=_origin_of(resource.fetch_origin),
        configured_not_advertised=any(s.configured_not_advertised for s in resource.sources),
    )


def _resource_link(resource: DiscoveredResource) -> SafeHttpUrlInfo | None:
    if resource.kind == "registry":
        return parse_safe_http_url(resource.resolved_registry_search_url)
    return parse_safe_http_url(resource_endpoint_url(resource) or resource.artifact.url)


def _loopback_callback_uri(url: str | None) -> str | None:
    safe = parse_safe_http_url(url)
    if safe is None or safe.scheme != "http" or safe.host not in {"localhost", "127.0.0.1", "::1"}:
        return None
    parsed = urlsplit(safe.url)
    if parsed.port is None or parsed.query or parsed.fragment:
        return None
    return safe.url


def _deliver_loopback_callback(uri: str, query: str) -> bool:
    # Contact the known listener directly: don't proxy or follow redirects carrying the code.
    parsed = urlsplit(uri)
    connection = HTTPConnection(parsed.netloc, timeout=5.0)
    try:
        connection.request("GET", urlunsplit(("", "", parsed.path or "/", query, "")))
        with connection.getresponse() as response:
            response.read(4096)
            return 200 <= response.status < 300
    finally:
        connection.close()


def _wrap_lines(text: str, *, width: int = 66, slot: str = "text") -> list[Text]:
    cleaned = sanitize_display_text(text, preserve_newlines=True).strip()
    style = resolve_style(slot)
    out: list[Text] = []
    for paragraph in cleaned.splitlines():
        stripped = paragraph.strip()
        if not stripped:
            if out:
                out.append(Text(""))
            continue
        out.extend(Text(line, style=style) for line in textwrap.wrap(stripped, width=width))
    return out


def _kv(key: str, value: str, *, slot: str = "text", link: SafeHttpUrlInfo | None = None) -> Text:
    row = Text()
    row.append(f"{key:<11} ", style=resolve_style("muted"))
    style = make_link_style(link.url) if link is not None else resolve_style(slot)
    row.append(sanitize_display_text(value, preserve_newlines=False), style=style)
    return row


def _resource_haystack(resource: DiscoveredResource) -> str:
    parts = (
        resource.name,
        resource.description,
        resource.identifier or "",
        resource.publisher or "",
        resource.artifact.url or "",
        kind_badge_label(resource.kind),
    )
    return " ".join(parts).casefold()


def _code_fence(body: str) -> str:
    longest = 0
    run = 0
    for ch in body:
        run = run + 1 if ch == "`" else 0
        longest = max(longest, run)
    return "`" * max(3, longest + 1)


class DiscoverySheet(FilterListNavMixin):
    """Interactive storefront sheet for ``/discover``, ``/mcp discover`` and ``/skills discover``."""

    def __init__(
        self,
        *,
        target_url: str | None = None,
        initial_query: str = "",
        initial_page: int = 1,
        preset_kind: ResourceKind | None = None,
        live_search_mode: LiveSearchMode = "same-site",
        site_registry: DiscoveryRegistryTarget | None = None,
        configured_registries: Sequence[DiscoveryRegistryTarget] = (),
        preset_endpoints: Sequence[DiscoveryEndpointPreset] = (),
        stream_site_fn: SiteStreamFactory | None = None,
        search_registry_fn: RegistrySearchFn | None = None,
        load_nested_catalog_fn: NestedCatalogFn | None = None,
        load_reader_fn: ResourceTextFn | None = None,
        fetch_doc_fn: ResourceTextFn | None = None,
        connect_mcp_fn: ConnectMcpFn | None = None,
        use_skill_fn: ResourceTextFn | None = None,
        install_skill_fn: InstallSkillFn | None = None,
        is_connected_fn: ResourcePredicate | None = None,
        is_installed_fn: ResourcePredicate | None = None,
        install_target_display: str = "",
        disclosed_origins: set[str] | None = None,
        copy_fn: Callable[[str, str], tuple[bool, str]] | None = None,
        copy_link_fn: Callable[[str], bool] | None = None,
        is_turn_active: Callable[[], bool] | None = None,
        debounce_s: float = SEARCH_DEBOUNCE_S,
        private_notice: str | None = None,
        actions: DiscoveryActions | None = None,
        navigate_actions_fn: Callable[[str], Awaitable[DiscoveryActions]] | None = None,
    ) -> None:
        self._target_url = target_url
        self._initial_query = initial_query.strip()
        self._initial_page = initial_page
        self._live_search_mode: LiveSearchMode = live_search_mode
        self._configured_site_registry = site_registry
        self._configured_registries = tuple(configured_registries)
        self._preset_endpoints = tuple(preset_endpoints)
        actions = actions or DiscoveryActions(
            stream_site_fn=stream_site_fn,
            search_registry_fn=search_registry_fn,
            load_nested_catalog_fn=load_nested_catalog_fn,
            load_reader_fn=load_reader_fn,
            fetch_doc_fn=fetch_doc_fn,
            connect_mcp_fn=connect_mcp_fn,
            use_skill_fn=use_skill_fn,
            install_skill_fn=install_skill_fn,
            private_notice=private_notice,
        )
        self._navigate_actions_fn = navigate_actions_fn
        self._is_connected_fn = is_connected_fn
        self._is_installed_fn = is_installed_fn
        self._install_target_display = install_target_display
        self._disclosed_origins = disclosed_origins if disclosed_origins is not None else set()
        self._copy_fn = copy_fn
        # Link targets may contain secrets; this hook must never write a fallback file.
        self._copy_link_fn = copy_link_fn if copy_link_fn is not None else copy_text_pure
        self._is_turn_active = is_turn_active
        self._debounce_s = debounce_s

        self._nav = FilterListNav(
            query=self._initial_query,
            focus="list" if target_url else "filter",
            page_step=_LIST_PAGE_STEP,
        )
        self._scope: DiscoveryScopeMode = "site" if target_url else "configured_registries"
        self._configured_idx = 0
        self._kind_idx = next(
            (i for i, (key, _, _) in enumerate(_KIND_TABS) if key == preset_kind), 0
        )
        root_label = url_host(target_url) or (target_url or "registries")
        self._views: list[_Page | _Reader] = [
            _Page(
                kind="site",
                label=root_label,
                actions=actions,
                url=target_url,
                site_origin=_origin_of(target_url),
                loading=bool(target_url and actions.stream_site_fn),
            )
        ]
        self._search_gen = 0
        self._search_task: asyncio.Task[None] | None = None
        self._pending_initial_query: str | None = self._initial_query or None
        self._pending_disclosure: _PendingDisclosure | None = None

        self._cursor_key: str | None = None
        self._show_detail = True
        self._reader_width: int | None = None
        self._edit: _UrlEdit | None = None
        self._goto: _GoToUrl | None = None
        self._armed_install: DiscoveredResource | None = None
        self._pending_connect: _PendingConnect | None = None

        self._connected: dict[str, tuple[str, int | None]] = {}
        self._installed: dict[str, str] = {}
        self._connected_order: list[str] = []
        self._installed_order: list[str] = []
        self._contacted: list[str] = []

        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"
        self._redraw_cb: Callable[[], None] | None = None
        self._finish_cb: Callable[[DiscoverySheetResult | None], None] | None = None
        self.finished_result: DiscoverySheetResult | None = None

    # ------------------------------------------------------------------
    # Host wiring
    # ------------------------------------------------------------------

    def set_redraw_callback(self, callback: Callable[[], None]) -> None:
        self._redraw_cb = callback

    def set_finish_callback(self, callback: Callable[[DiscoverySheetResult | None], None]) -> None:
        self._finish_cb = callback

    def set_viewport(self, cols: int, rows: int) -> None:
        self._reader_width = max(1, cols - 3) if compact_viewport(cols, rows) else None

    def on_effect_error(self, exc: Exception) -> None:
        self._set_status(f"action failed: {exc}", "error")

    def _redraw(self) -> None:
        if self._redraw_cb is not None:
            self._redraw_cb()

    def _finish(self, result: DiscoverySheetResult | None) -> None:
        self.finished_result = result
        if self._finish_cb is not None:
            self._finish_cb(result)

    def _set_status(self, text: str, kind: Literal["info", "warning", "error"] = "info") -> None:
        self._status = sanitize_display_text(text, preserve_newlines=False)
        self._status_kind = kind

    def _turn_active(self) -> bool:
        return bool(self._is_turn_active()) if self._is_turn_active is not None else False

    def _guard_pending_verification(self) -> bool:
        # A later catalog can invalidate an already visible card or skill.
        if self._top_page().loading:
            self._set_status("Wait for discovery to finish verifying resources.", "warning")
            return True
        return False

    def _guard_mutation(self) -> bool:
        if self._turn_active():
            self._set_status(_MUTATION_GUARD_MESSAGE, "warning")
            return True
        return False

    # ------------------------------------------------------------------
    # Public state (tests and host)
    # ------------------------------------------------------------------

    @property
    def scope(self) -> DiscoveryScopeMode:
        return self._scope

    @property
    def kind_tab(self) -> str:
        return _KIND_TABS[self._kind_idx][0]

    @property
    def view_depth(self) -> int:
        return len(self._views)

    @property
    def in_reader(self) -> bool:
        return isinstance(self._views[-1], _Reader)

    @property
    def cursor_key(self) -> str | None:
        nodes = self._build_nodes()
        idx = self._resolve_cursor(nodes)
        return nodes[idx].key if nodes else None

    @property
    def contacted_origins(self) -> tuple[str, ...]:
        return tuple(self._contacted)

    def row_keys(self) -> list[str]:
        return [n.key for n in self._build_nodes()]

    # ------------------------------------------------------------------
    # Views, scope and registry targets
    # ------------------------------------------------------------------

    @property
    def _root(self) -> _Page:
        root = self._views[0]
        assert isinstance(root, _Page)
        return root

    def _top_page(self) -> _Page:
        for view in reversed(self._views):
            if isinstance(view, _Page):
                return view
        return self._root

    def _at_root(self) -> bool:
        return len(self._views) == 1

    def _site_registry_target(self, page: _Page) -> DiscoveryRegistryTarget | None:
        snap = page.snapshot
        if snap is not None:
            for res in (*snap.registries, *(r for r in snap.resources if r.kind == "registry")):
                if res.is_referral:
                    continue
                if target := _registry_target_from_resource(res, page.site_origin):
                    return target
        return self._configured_site_registry if page is self._root else None

    def _search_for(self, target: DiscoveryRegistryTarget) -> _RegistrySearch:
        searches = self._top_page().searches
        if target not in searches:
            searches[target] = _RegistrySearch(target=target)
        return searches[target]

    def _active_search(self) -> _RegistrySearch | None:
        page = self._top_page()
        if page.kind in ("registry", "referrals"):
            return page.registry
        if page is self._root and self._scope == "configured_registries":
            if not self._configured_registries:
                return None
            idx = self._configured_idx % len(self._configured_registries)
            return self._search_for(self._configured_registries[idx])
        target = self._site_registry_target(page)
        return self._search_for(target) if target is not None else None

    def _active_actions(self) -> DiscoveryActions:
        page = self._top_page()
        if page is self._root and self._scope != "site":
            search = self._active_search()
            if search is not None:
                return page.actions.for_registry(search.target)
        return page.actions

    def _resource_actions(self, resource: DiscoveredResource) -> DiscoveryActions:
        actions = self._active_actions()
        # An external registry's hits can appear alongside the site's own resources.
        actions = actions.for_url(resource.fetch_origin)
        return actions.for_url(resource.artifact.url) if resource.artifact.url else actions

    def _scope_cycle(self) -> list[tuple[DiscoveryScopeMode, int]]:
        cycle: list[tuple[DiscoveryScopeMode, int]] = []
        if self._target_url:
            cycle.append(("site", 0))
            if self._site_registry_target(self._root) is not None:
                cycle.append(("site_registry", 0))
        cycle.extend(("configured_registries", i) for i in range(len(self._configured_registries)))
        return cycle

    def _is_live(self, target: DiscoveryRegistryTarget) -> bool:
        return (
            self._live_search_mode == "same-site"
            and target.first_party
            and not target.configured_not_advertised
        )

    def _needs_disclosure(self, target: DiscoveryRegistryTarget) -> bool:
        if target.first_party and not target.configured_not_advertised:
            return False
        if target.user_configured:
            return False
        return _origin_of(target.url) not in self._disclosed_origins

    def _kind_filter(self) -> tuple[ResourceKind, ...]:
        return _KIND_TABS[self._kind_idx][2]

    def _kind_allows(self, kind: str) -> bool:
        allowed = self._kind_filter()
        return not allowed or kind in allowed

    def _search_kinds(self) -> tuple[ResourceKind, ...]:
        return _KIND_TABS[self._kind_idx][2]

    def _record_contact(self, url: str | None) -> None:
        host = url_host(url)
        if host and host not in self._contacted:
            self._contacted.append(host)

    # ------------------------------------------------------------------
    # Streaming & search effects
    # ------------------------------------------------------------------

    def initial_effect(self) -> Callable[[], Awaitable[None]] | None:
        root = self._root
        start_stream = bool(root.url) and root.actions.stream_site_fn is not None
        root.loading = start_stream
        # Without a stream, no registry can be advertised later: drop an unanswerable query.
        if not start_stream and self._active_search() is None:
            self._pending_initial_query = None
        if not start_stream and self._pending_initial_query is None:
            return None
        if start_stream:
            self._set_status(f"inspecting {root.label}…")

        async def _startup() -> None:
            if start_stream:
                await self._consume_stream(root)
            # Wait for a stable registry choice before disclosing the query:
            # later probes may supersede a fallback or invalidate a digest.
            query = self._pending_initial_query
            self._pending_initial_query = None
            search = self._active_search()
            if query and search:
                step = self._request_search(search, query, page=self._initial_page)
                self._redraw()
                if step.effect:
                    await step.effect()

        return _startup

    async def _consume_stream(self, page: _Page) -> None:
        assert page.actions.stream_site_fn is not None and page.url is not None
        page.loading = True
        stream = page.actions.stream_site_fn(page.url)
        try:
            async for event in stream:
                page.snapshot = event.snapshot
                for origin in event.snapshot.origins_contacted:
                    self._record_contact(origin)
                self._redraw()
        except Exception as exc:  # surface stream failures without killing the sheet
            page.error = str(exc)
            self._set_status(f"inspection failed: {exc}", "error")
        finally:
            if inspect.isasyncgen(stream):
                await stream.aclose()
            page.loading = False
            if self._status.startswith("inspecting "):
                self._set_status("")
            self._redraw()

    def _bump_gen(self) -> int:
        self._pending_initial_query = None
        if self._search_task is not None and not self._search_task.done():
            self._search_task.cancel()
            self._search_task = None
        for view in self._views:
            if isinstance(view, _Page):
                if view.registry is not None:
                    view.registry.loading = False
                for search in view.searches.values():
                    search.loading = False
        self._search_gen += 1
        return self._search_gen

    async def _run_search(
        self, search: _RegistrySearch, query: str, page: int, gen: int, *, debounce: bool = False
    ) -> None:
        if gen != self._search_gen:
            return
        task = asyncio.current_task()
        self._search_task = task
        try:
            if debounce:
                await asyncio.sleep(self._debounce_s)
            if gen == self._search_gen and search is self._active_search():
                await self._fetch_results(search, query, page, gen)
        finally:
            if self._search_task is task:
                self._search_task = None
                search.loading = False

    async def _fetch_results(
        self, search: _RegistrySearch, query: str, page: int, gen: int
    ) -> None:
        fn = self._top_page().actions.for_registry(search.target).search_registry_fn
        if fn is None:
            search.error = "registry search unavailable"
            return
        search.loading = True
        self._record_contact(search.target.url)
        self._redraw()
        token = search.next_page_token if page > 1 and search.query == query else None
        try:
            params = inspect.signature(fn).parameters
            accepts_token = len(params) >= 5 or any(
                p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values()
            )
            snap = (
                await fn(search.target.url, query, page, self._search_kinds(), token)
                if accepts_token
                else await fn(search.target.url, query, page, self._search_kinds())
            )
        except Exception as exc:
            if gen == self._search_gen:
                search.loading = False
                search.error = str(exc)
                self._set_status(f"search failed: {exc}", "error")
            return
        if gen != self._search_gen:
            return  # stale response for an outdated query
        raw_hits = snap.registry_results or tuple(r for r in snap.resources if r.kind != "registry")
        hits = [r for r in raw_hits if not r.is_referral]
        referrals = [r for r in raw_hits if r.is_referral] + list(snap.registries)
        if page <= 1:
            search.results = hits
        else:
            known = {r.resource_id for r in search.results}
            search.results.extend(r for r in hits if r.resource_id not in known)
        search.referrals = referrals
        search.page = page
        search.query = query
        search.has_more = snap.has_more
        search.next_page_token = snap.next_page_token
        search.loading = False
        search.searched = True
        search.error = ""
        for origin in snap.origins_contacted:
            self._record_contact(origin)
        # The echo is computed from the current snapshot on every frame.
        # Don't shadow it or overwrite an outstanding confirmation prompt.
        if self._status.startswith("searching "):
            self._set_status("")
        self._redraw()

    def _debounced_search(
        self, search: _RegistrySearch, query: str
    ) -> SheetStep[DiscoverySheetResult | None]:
        gen = self._bump_gen()

        async def _debounced() -> None:
            await self._run_search(search, query, 1, gen, debounce=True)

        return SheetStep(effect=_debounced)

    def _request_search(
        self, search: _RegistrySearch, query: str, *, page: int = 1
    ) -> SheetStep[DiscoverySheetResult | None]:
        if self._top_page().actions.search_registry_fn is None:
            self._set_status("registry search unavailable", "warning")
            return SheetStep()
        if not query.strip():
            self._set_status(f"type a query to search {search.target.display}")
            return SheetStep()
        self._pending_initial_query = None
        if self._needs_disclosure(search.target):
            self._pending_disclosure = _PendingDisclosure(search.target.url, query, page)
            self._set_status(
                f'⏎ send "{query}" to {search.target.host} (third-party)? · ⏎ confirm · esc cancel',
                "warning",
            )
            return SheetStep()
        return self._start_search(search, query, page)

    def _start_search(
        self, search: _RegistrySearch, query: str, page: int
    ) -> SheetStep[DiscoverySheetResult | None]:
        gen = self._bump_gen()
        search.loading = True
        self._set_status(f"searching {search.target.display}…")

        async def _search() -> None:
            await self._run_search(search, query, page, gen)

        return SheetStep(effect=_search)

    def _confirm_disclosure(self) -> SheetStep[DiscoverySheetResult | None]:
        pending = self._pending_disclosure
        self._pending_disclosure = None
        if pending is None:
            return SheetStep()
        search = self._active_search()
        if search is None or search.target.url != pending.search_key:
            self._set_status("registry changed — review before searching", "warning")
            return SheetStep()
        self._disclosed_origins.add(_origin_of(search.target.url))
        return self._start_search(search, pending.query, pending.page)

    def _on_query_changed(self) -> SheetStep[DiscoverySheetResult | None]:
        self._cursor_key = None
        self._pending_disclosure = None
        search = self._active_search()
        if search is None or not self._is_live(search.target):
            self._bump_gen()
            return SheetStep()
        query = self._query.strip()
        if len(query) >= MIN_LIVE_QUERY_CHARS:
            return self._debounced_search(search, query)
        self._bump_gen()  # invalidate in-flight responses for the longer query
        return SheetStep()

    # ------------------------------------------------------------------
    # Row model
    # ------------------------------------------------------------------

    def _query_matches(self, resource: DiscoveredResource) -> bool:
        tokens = self._query.casefold().split()
        if not tokens:
            return True
        hay = _resource_haystack(resource)
        return all(tok in hay for tok in tokens)

    def _featured(self, page: _Page) -> list[DiscoveredResource]:
        if page.snapshot is None:
            return []
        seen: set[str] = set()
        out: list[DiscoveredResource] = []
        for res in page.snapshot.resources:
            if res.kind == "registry" or res.resource_id in seen:
                continue
            seen.add(res.resource_id)
            out.append(res)
        return out

    @staticmethod
    def _same_item(a: DiscoveredResource, b: DiscoveredResource) -> bool:
        if a.identifier and a.identifier == b.identifier and a.version == b.version:
            return True
        return bool(a.artifact.url) and a.artifact.url == b.artifact.url

    def _also_in_registry(self, resource: DiscoveredResource) -> bool:
        search = self._active_search() if self._top_page() is self._root else None
        if search is None:
            return False
        return any(self._same_item(resource, hit) for hit in search.results)

    def _build_nodes(self) -> list[_Node]:
        page = self._top_page()
        nodes: list[_Node] = []
        if page.kind == "referrals":
            for res in page.referrals:
                if self._query_matches(res):
                    nodes.append(
                        _Node(
                            key=f"hit:{res.resource_id}", role="hit", label=res.name, resource=res
                        )
                    )
            return nodes
        if self._goto is not None:
            return self._preset_nodes(page, filter_text=self._goto.buf)
        show_featured = page is not self._root or self._scope == "site"
        featured = self._featured(page) if show_featured else []
        if show_featured and page.kind in ("site", "catalog"):
            nodes.extend(self._featured_nodes(page, featured))
        search = self._active_search()
        if search is not None:
            nodes.extend(self._search_nodes(search, featured))
        if self._preset_endpoints and page is self._root and self.kind_tab in ("all", "catalog"):
            nodes.extend(self._preset_nodes(page, filter_text=self._query))
        if show_featured and page.snapshot is not None:
            nodes.extend(self._probe_nodes(page))
        return nodes

    @staticmethod
    def _preset_matches(preset: DiscoveryEndpointPreset, filter_text: str) -> bool:
        tokens = filter_text.casefold().split()
        if not tokens:
            return True
        hay = " ".join(
            (preset.label, preset.url, preset.description, preset.entry_kind, *preset.aliases)
        ).casefold()
        return all(tok in hay for tok in tokens)

    def _preset_nodes(self, page: _Page, *, filter_text: str) -> list[_Node]:
        if not self._preset_endpoints:
            return []
        matched = [p for p in self._preset_endpoints if self._preset_matches(p, filter_text)]
        if not matched:
            return []
        sec_key = "section:presets"
        nodes: list[_Node] = [
            _Node(
                key=sec_key,
                role="section",
                label="Explore Endpoints",
                count=len(matched),
                section="presets",
            )
        ]
        if self._goto is None and sec_key in page.folded:
            return nodes
        for preset in matched:
            nodes.append(
                _Node(
                    key=f"preset:{preset.url}",
                    role="preset",
                    label=preset.label,
                    preset=preset,
                    meta=preset.description,
                    section="presets",
                )
            )
        return nodes

    def _group_card_children(
        self, section_items: list[DiscoveredResource]
    ) -> tuple[list[DiscoveredResource], dict[str, list[DiscoveredResource]]]:
        primary_by_url: dict[str, DiscoveredResource] = {}
        for item in section_items:
            meta = item.metadata or {}
            if "parent_card_url" not in meta and item.artifact.url:
                primary_by_url.setdefault(normalized_url(item.artifact.url), item)
        top_items: list[DiscoveredResource] = []
        children_by_parent: dict[str, list[DiscoveredResource]] = {}
        for item in section_items:
            parent_url = (item.metadata or {}).get("parent_card_url")
            parent = (
                primary_by_url.get(normalized_url(parent_url))
                if isinstance(parent_url, str) and parent_url
                else None
            )
            if parent is not None and parent.resource_id != item.resource_id:
                children_by_parent.setdefault(parent.resource_id, []).append(item)
            else:
                top_items.append(item)
        return top_items, children_by_parent

    def _featured_nodes(self, page: _Page, featured: list[DiscoveredResource]) -> list[_Node]:
        nodes: list[_Node] = []
        empty: list[str] = []
        has_query = bool(self._query.strip())
        non_empty_sections = sum(
            1
            for key, _title in DISCOVERY_SECTIONS
            if self._kind_allows(key)
            and any(section_for_kind(r.kind) == key and self._query_matches(r) for r in featured)
        )
        for key, title in DISCOVERY_SECTIONS:
            if not self._kind_allows(key):
                continue
            all_sec_items = [r for r in featured if section_for_kind(r.kind) == key]
            matched_items = [r for r in all_sec_items if self._query_matches(r)]
            if not matched_items:
                if page.loading and not has_query and key != "other":
                    nodes.append(
                        _Node(
                            key=f"section:{key}",
                            role="section",
                            label=title,
                            meta="◌ probing…",
                            dim=True,
                            section=key,
                        )
                    )
                elif key != "other":
                    empty.append(title.split(" (")[0].lower())
                continue
            top_items, children_by_parent = self._group_card_children(all_sec_items)
            sec_key = f"section:{key}"
            nodes.append(
                _Node(
                    key=sec_key,
                    role="section",
                    label=title,
                    count=len(matched_items),
                    section=key,
                    children=tuple(matched_items),
                )
            )
            if sec_key in page.folded:
                continue
            if not has_query:
                cap_overview = (
                    self.kind_tab == "all"
                    and non_empty_sections > 1
                    and len(top_items) > _ALL_TAB_SECTION_CAP_THRESHOLD
                    and key not in page.expanded_sections
                )
                visible_top = top_items[:_ALL_TAB_SECTION_PREVIEW] if cap_overview else top_items
                for r in visible_top:
                    children = children_by_parent.get(r.resource_id, [])
                    card_fold_key = f"card:{r.resource_id}" if children else ""
                    unfolded = bool(children and card_fold_key in page.unfolded_cards)
                    nodes.append(
                        _Node(
                            key=f"item:{r.resource_id}",
                            role="item",
                            label=r.name,
                            resource=r,
                            section=key,
                            fold_key=card_fold_key,
                            folded_state=(not unfolded) if children else None,
                            child_count=len(children),
                            children=tuple(children),
                        )
                    )
                    if unfolded:
                        parent_node_key = f"item:{r.resource_id}"
                        nodes.extend(
                            _Node(
                                key=f"item:{child.resource_id}",
                                role="item",
                                label=child.name,
                                resource=child,
                                section=key,
                                depth=2,
                                parent_key=parent_node_key,
                            )
                            for child in children
                        )
                if cap_overview:
                    hidden = top_items[_ALL_TAB_SECTION_PREVIEW:]
                    short_title = title.split(" (")[0].lower()
                    nodes.append(
                        _Node(
                            key=f"more_sec:{key}",
                            role="more_sec",
                            label=f"{len(hidden)} more in {short_title}…",
                            meta="⏎ show all",
                            count=len(hidden),
                            section=key,
                            children=tuple(hidden),
                        )
                    )
                continue

            for r in top_items:
                children = children_by_parent.get(r.resource_id, [])
                matched_children = [c for c in children if self._query_matches(c)]
                parent_matched = self._query_matches(r)
                if not parent_matched and not matched_children:
                    continue
                card_fold_key = f"card:{r.resource_id}" if children else ""
                shown_children = (
                    matched_children
                    if matched_children
                    else (children if card_fold_key in page.unfolded_cards else [])
                )
                nodes.append(
                    _Node(
                        key=f"item:{r.resource_id}",
                        role="item",
                        label=r.name,
                        resource=r,
                        section=key,
                        fold_key=card_fold_key,
                        folded_state=(not bool(shown_children)) if children else None,
                        child_count=len(children),
                        children=tuple(children),
                    )
                )
                if shown_children:
                    parent_node_key = f"item:{r.resource_id}"
                    nodes.extend(
                        _Node(
                            key=f"item:{child.resource_id}",
                            role="item",
                            label=child.name,
                            resource=child,
                            section=key,
                            depth=2,
                            parent_key=parent_node_key,
                        )
                        for child in shown_children
                    )
        if not page.loading and empty and page.snapshot is not None:
            prefix = "no local matches in" if has_query else "nothing advertised for"
            nodes.append(
                _Node(
                    key="footer:empty",
                    role="footer",
                    label=f"{prefix}: {', '.join(empty)}",
                    meta=", ".join(empty),
                    dim=True,
                )
            )
        return nodes

    def _search_nodes(
        self, search: _RegistrySearch, featured: list[DiscoveredResource]
    ) -> list[_Node]:
        target = search.target
        has_ext_trail = not target.first_party and bool(target.host)
        title = "ARD Search" if has_ext_trail else f"ARD Search · {target.host or target.display}"
        nodes = [
            _Node(
                key=f"search:{target.url}",
                role="search",
                label=title,
                meta=self._search_state(search),
                section="search",
            )
        ]
        page = self._top_page()
        if "section:search" in page.folded:
            return nodes
        for hit in search.results:
            if any(self._same_item(hit, item) for item in featured):
                continue  # merged into the featured row ("also in registry")
            if not self._kind_allows(hit.kind):
                continue
            nodes.append(
                _Node(
                    key=f"hit:{hit.resource_id}",
                    role="hit",
                    label=hit.name,
                    resource=hit,
                    section="search",
                )
            )
        if search.has_more and not search.loading:
            nodes.append(
                _Node(
                    key=f"more:{target.url}",
                    role="more",
                    label="… more results ⏎",
                    section="search",
                )
            )
        if search.referrals:
            hosts = sorted(
                {url_host(r.resolved_registry_search_url) for r in search.referrals} - {""}
            )
            shown = ", ".join(hosts[:2]) + (f", +{len(hosts) - 2}" if len(hosts) > 2 else "")
            noun = "registry" if len(search.referrals) == 1 else "registries"
            nodes.append(
                _Node(
                    key=f"referrals:{target.url}",
                    role="referrals",
                    label=f"{len(search.referrals)} related {noun} ({shown}) · ⏎ search",
                    section="search",
                )
            )
        return nodes

    def _probe_nodes(self, page: _Page) -> list[_Node]:
        snap = page.snapshot
        assert snap is not None
        total = len(snap.probes) + len(snap.diagnostics)
        if total == 0:
            return []
        sec_key = "section:probes"
        nodes = [
            _Node(
                key=sec_key,
                role="section",
                label=f"Probes ({len(snap.probes)})",
                count=total,
                section="probes",
            )
        ]
        if sec_key in page.folded:
            return nodes
        for probe in snap.probes:
            meta = probe.status + (f" · {probe.item_count} items" if probe.item_count else "")
            if probe.detail:
                meta += f" · {probe.detail}"
            nodes.append(
                _Node(
                    key=f"probe:{probe.url}",
                    role="probe",
                    label=probe.label,
                    meta=meta,
                    section="probes",
                )
            )
        for idx, diag in enumerate(snap.diagnostics):
            nodes.append(
                _Node(
                    key=f"diag:{idx}:{diag.code}",
                    role="diag",
                    label=f"{diag.level}: {diag.code}",
                    meta=diag.message,
                    section="probes",
                )
            )
        return nodes

    def _search_state(self, search: _RegistrySearch) -> str:
        if search.loading:
            return f"searching {search.target.host or search.target.display}…"
        if search.error:
            return f"⚠ {search.error}"
        if search.searched:
            more = " · more" if search.has_more else ""
            return f'"{search.query}" · {len(search.results)} · p{search.page}{more}'
        if self._is_live(search.target):
            return f"type ≥{MIN_LIVE_QUERY_CHARS} chars to search"
        if not self._in_search_view():
            return "⏎ external /search"
        return "⏎ run external query"

    def _search_echo(self, search: _RegistrySearch) -> str:
        if not search.searched:
            return ""
        page = self._top_page()
        local = 0
        if page.kind in ("site", "catalog") and (page is not self._root or self._scope == "site"):
            local = (
                sum(1 for r in self._featured(page) if self._query_matches(r))
                if self._query.strip()
                else 0
            )
        if not self._in_search_view():
            return f'"{search.query}" · {local} here · {len(search.results)} in registry'
        return f'"{search.query}" · {len(search.results)} in {search.target.display}'

    def _resolve_cursor(self, nodes: Sequence[_Node]) -> int:
        if not nodes:
            self._cursor = 0
            return 0
        keys = [n.key for n in nodes]
        if self._cursor_key is not None and self._cursor_key in keys:
            idx = keys.index(self._cursor_key)
        else:
            idx = next((i for i, n in enumerate(nodes) if n.selectable), -1)
            if idx >= 0:
                self._cursor_key = nodes[idx].key
            else:
                idx = max(0, min(self._cursor, len(nodes) - 1))
        self._cursor = idx
        return idx

    def _current_node(self, nodes: Sequence[_Node] | None = None) -> _Node | None:
        resolved = self._build_nodes() if nodes is None else nodes
        if not resolved:
            return None
        return resolved[self._resolve_cursor(resolved)]

    # ------------------------------------------------------------------
    # Runtime state reconciliation
    # ------------------------------------------------------------------

    def _connected_state(self, resource: DiscoveredResource) -> tuple[str, int | None] | None:
        if resource.resource_id in self._connected:
            return self._connected[resource.resource_id]
        if self._is_connected_fn is not None and self._is_connected_fn(resource):
            return (resource.name, None)
        return None

    def _installed_state(self, resource: DiscoveredResource) -> str | None:
        if resource.resource_id in self._installed:
            return self._installed[resource.resource_id]
        if self._is_installed_fn is not None and self._is_installed_fn(resource):
            return resource.name
        return None

    def _state_text(self, resource: DiscoveredResource) -> str:
        if resource.kind == "mcp" and (conn := self._connected_state(resource)) is not None:
            tools = f" · {conn[1]} tools" if conn[1] is not None else ""
            return f"connected{tools}"
        if resource.kind == "skill" and self._installed_state(resource) is not None:
            return "installed"
        return ""

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _to_row(self, node: _Node, glyphs: GlyphSet, page: _Page) -> SheetRow:
        if node.role in ("section", "search"):
            if node.role == "section":
                meta = node.meta or (str(node.count) if node.count else "—")
            else:
                meta = node.meta
            badge = ""
            trail = ""
            if node.role == "search":
                search = self._active_search()
                if search is not None:
                    if search.target.configured_not_advertised:
                        badge = "configured · not advertised"
                    if not search.target.first_party and search.target.host:
                        trail = f"↗ {search.target.host}"
            return SheetRow(
                key=node.key,
                label=node.label,
                meta=meta,
                badge=badge,
                depth=0,
                folded=("section:search" if node.role == "search" else node.key) in page.folded,
                dim=node.dim,
                trail=trail,
            )
        if node.role == "preset" and node.preset is not None:
            preset = node.preset
            kind_trail = {
                "site": "site discovery",
                "catalog": "ai-catalog",
                "ard_search": "ARD /search",
            }[preset.entry_kind]
            is_current = bool(
                page.url
                and preset.entry_kind != "ard_search"
                and normalized_url(page.url) == normalized_url(preset.url)
            )
            trail = f"current · {kind_trail}" if is_current else kind_trail
            return SheetRow(
                key=node.key,
                label=node.label,
                meta=node.meta,
                depth=1,
                state_glyph=glyphs.done_dot if is_current else "",
                state_slot="state.ok_tick",
                trail=trail,
                trail_slot="muted",
            )
        if node.role == "more_sec":
            return SheetRow(
                key=node.key,
                label=node.label,
                trail=node.meta,
                depth=1,
                folded=True,
                dim=True,
                trail_slot="muted",
            )
        if node.role in ("more", "referrals", "footer"):
            return SheetRow(
                key=node.key,
                label=node.label,
                depth=1,
                dim=node.role == "footer",
                meta_slot="muted",
            )
        if node.role in ("probe", "diag"):
            slot = (
                "state.fail_dim"
                if node.meta.startswith(("error", "blocked")) or node.label.startswith("error")
                else "muted"
            )
            return SheetRow(
                key=node.key,
                label=node.label,
                meta=node.meta,
                depth=1,
                meta_slot=slot,
                wrap_meta=node.role == "diag",
            )
        res = node.resource
        assert res is not None
        trail_parts: list[str] = []
        if node.folded_state is True and node.child_count > 0:
            trail_parts.append(f"+{node.child_count} endpoints")
        if _shows_digest(res):
            trail_parts.append(_row_digest_short(res))
        if auth := auth_words(res):
            trail_parts.append(auth)
        if node.role == "hit" and self.kind_tab == "all":
            trail_parts.append(kind_badge_label(res.kind))
        if node.role == "item" and self._also_in_registry(res):
            trail_parts.append("also in registry")
        pending = self._pending_connect
        is_connecting = pending is not None and pending.resource_id == res.resource_id
        state = (
            ("OAuth sign-in" if pending and pending.auth_link else "connecting…")
            if is_connecting
            else self._state_text(res)
        )
        row_label = sanitize_display_text(
            res.name or res.identifier or "(unnamed)", preserve_newlines=False
        )
        destination = _resource_link(res) or parse_safe_http_url(res.fetch_origin)
        host = destination.host if destination is not None else ""
        if res.first_party:
            # In single-site scope, first-party is the norm; avoid repeating truncated badges.
            badge, badge_slot = (
                ("", "muted") if self._scope == "site" else ("first-party", "state.ok_dim")
            )
        else:
            if node.depth >= 2 and host and host == row_label.lower():
                ext_badge = ""
            else:
                ext_badge = (
                    "↗" if host and host == row_label.lower() else (f"↗ {host}" if host else "↗")
                )
            badge, badge_slot = (ext_badge, "muted")
        state_glyph = glyphs.idle if is_connecting else (glyphs.done_dot if state else "")
        state_slot = (
            ("role.system" if pending and pending.auth_link else "muted")
            if is_connecting
            else "state.ok_tick"
        )
        return SheetRow(
            key=node.key,
            label=row_label,
            meta=sanitize_display_text(res.description, preserve_newlines=False),
            badge=badge,
            badge_slot=badge_slot,
            depth=node.depth,
            folded=node.folded_state,
            state_glyph=state_glyph,
            state_slot=state_slot,
            dim=not res.is_actionable,
            trail=" · ".join([*([state] if state else []), *trail_parts]),
            trail_slot="state.fail_dim" if res.digest_state == "invalid" else "muted",
        )

    def _preview_bullet_lines(
        self,
        items: tuple[DiscoveredResource, ...] | list[DiscoveredResource],
        *,
        limit: int = 10,
        child_counts: dict[str, int] | None = None,
    ) -> list[Text]:
        muted = resolve_style("muted")
        text_s = resolve_style("text")
        out: list[Text] = []
        for item in items[:limit]:
            row_t = Text("• ", style=muted)
            row_t.append(
                sanitize_display_text(
                    item.name or item.identifier or "(unnamed)", preserve_newlines=False
                ),
                style=text_s,
            )
            extra = (child_counts or {}).get(item.resource_id, 0)
            if extra:
                row_t.append(f" (+{extra} endpoints)", style=muted)
            elif item.description:
                desc_1 = sanitize_display_text(item.description, preserve_newlines=False)
                if len(desc_1) > 44:
                    desc_1 = f"{desc_1[:43].rstrip()}…"
                row_t.append(f" — {desc_1}", style=muted)
            out.append(row_t)
        if len(items) > limit:
            out.append(Text(f"… +{len(items) - limit} more", style=muted))
        return out

    def _node_link(self, node: _Node | None) -> SafeHttpUrlInfo | None:
        if node is None:
            return None
        if node.resource is not None:
            return _resource_link(node.resource)
        if node.role == "search" and (search := self._active_search()) is not None:
            return parse_safe_http_url(search.target.url)
        return None

    def _detail(self, node: _Node | None, page: _Page) -> SheetDetail | None:
        pending = self._pending_connect
        oauth_active = pending is not None and pending.oauth_started
        show_selection = self._show_detail and node is not None
        if not show_selection:
            if pending is not None and oauth_active:
                return SheetDetail(
                    lines=tuple(self._oauth_detail_lines(pending)),
                    selectable=False,
                    scroll=self._detail_scroll,
                    keep_at_narrow=True,
                )
            return None
        assert node is not None
        muted = resolve_style("muted")
        lines: list[Text] = []
        if pending is not None and (
            oauth_active or (node.resource and pending.resource_id == node.resource.resource_id)
        ):
            lines.extend(self._oauth_detail_lines(pending))
            lines.append(Text(""))
        if node.resource is None:
            detail_meta = ""
            if node.role == "preset" and node.preset is not None:
                preset = node.preset
                detail_meta = {
                    "site": "site",
                    "catalog": "ai-catalog",
                    "ard_search": "ARD /search",
                }[preset.entry_kind]
                lines.extend(_wrap_lines(preset.description))
                lines.append(Text(""))
                mode_desc = {
                    "site": "Site discovery — probes .well-known & Link headers; filter locally",
                    "catalog": "Direct AI Catalog — loads ai-catalog.json; filter locally & drill in",
                    "ard_search": "ARD /search — sends external POST /search queries on ⏎",
                }[preset.entry_kind]
                lines.append(_kv("mode", mode_desc))
                lines.append(_kv("url", preset.url))
                lines.append(Text(""))
                lines.append(Text("⏎ open endpoint · g enter any URL", style=muted))
            elif node.role == "section" and node.section == "presets":
                detail_meta = "directory"
                lines.append(
                    Text(
                        "Curated discovery hubs, AI Catalogs, and ARD /search endpoints:",
                        style=muted,
                    )
                )
                lines.append(Text(""))
                for preset in self._preset_endpoints:
                    row_t = Text("• ", style=muted)
                    row_t.append(preset.label, style=resolve_style("text"))
                    row_t.append(f" — {preset.description}", style=muted)
                    lines.append(row_t)
                lines.append(Text(""))
                lines.append(Text("⏎ / space fold · g enter any custom URL", style=muted))
            elif node.role == "search":
                detail_meta = "ARD /search"
                search = self._active_search()
                if search is not None:
                    tgt = search.target
                    link = self._node_link(node)
                    lines.append(_kv("endpoint", tgt.url, link=link))
                    lines.append(_kv("service", "ARD /search (external POST query)"))
                    origin = "first-party" if tgt.first_party else f"third-party: {tgt.host}"
                    if tgt.configured_not_advertised:
                        origin += " · configured locally, not advertised by the site"
                    lines.append(_kv("origin", origin))
                    mode = (
                        "as you type"
                        if self._is_live(tgt)
                        else "external request on ⏎ (asks before first third-party contact)"
                    )
                    lines.append(_kv("query mode", mode))
                    if search.error:
                        lines.append(_kv("error", search.error, slot="state.fail"))
                    lines.append(Text(""))
                    lines.append(
                        Text(
                            "⏎ open dedicated search view (or run current query)",
                            style=muted,
                        )
                    )
            elif node.role == "probe":
                detail_meta = "probe"
                lines.append(_kv("probe", node.key.removeprefix("probe:")))
                lines.append(_kv("status", node.meta))
            elif node.role == "diag":
                detail_meta = "diagnostic"
                lines.extend(_wrap_lines(node.meta))
            elif node.role == "section" and node.section == "probes":
                detail_meta = "section"
                if page.snapshot is not None:
                    lines.append(Text("Every request made for this view:", style=muted))
                    lines.extend(_kv(p.status, p.url) for p in page.snapshot.probes)
                lines.append(Text(""))
                lines.append(Text("⏎ / space / ←→ fold or unfold", style=muted))
            elif node.role == "section":
                detail_meta = "section"
                is_folded = node.key in page.folded
                if page.loading and not node.children:
                    lines.append(Text("Probing well-known capability endpoints…", style=muted))
                else:
                    state_word = "folded" if is_folded else "expanded"
                    lines.append(_kv("items", f"{node.count} ({state_word})"))
                    if node.children:
                        top_preview, preview_children = self._group_card_children(
                            list(node.children)
                        )
                        counts = {k: len(v) for k, v in preview_children.items()}
                        lines.append(Text(""))
                        lines.extend(self._preview_bullet_lines(top_preview, child_counts=counts))
                    lines.append(Text(""))
                    lines.append(
                        Text(
                            "⏎ / space / ←→ fold or unfold · tab filter by kind",
                            style=muted,
                        )
                    )
            elif node.role == "more_sec":
                detail_meta = "overview"
                lines.append(
                    Text(f"{node.count} more advertised items in this section:", style=muted)
                )
                if node.children:
                    lines.append(Text(""))
                    lines.extend(self._preview_bullet_lines(node.children, limit=12))
                lines.append(Text(""))
                lines.append(
                    Text("⏎ / space / → show all in place · tab filter by kind", style=muted)
                )
            elif node.role == "more":
                detail_meta = "pagination"
                lines.append(Text("Load the next page of registry search results.", style=muted))
                lines.append(Text(""))
                lines.append(Text("⏎ fetch next page", style=muted))
            elif node.role == "referrals":
                detail_meta = "referrals"
                lines.append(Text("Related registries returned as referrals.", style=muted))
                lines.append(
                    Text(
                        "⏎ lists them; each query asks before contacting a new origin.", style=muted
                    )
                )
            elif node.role == "footer":
                detail_meta = "summary"
                lines.append(Text("Capability kinds without local matches here:", style=muted))
                if node.meta:
                    lines.extend(_wrap_lines(node.meta))
                lines.append(Text(""))
                lines.append(Text("ctrl+t switch scope to search registries", style=muted))
            if not lines:
                lines.append(Text(node.meta or node.label, style=muted))
            return SheetDetail(
                lines=tuple(lines),
                title=node.label,
                meta=detail_meta,
                scroll=self._detail_scroll,
                keep_at_narrow=oauth_active,
                selectable=not oauth_active,
            )

        res = node.resource
        link = self._node_link(node)
        ep_url = resource_endpoint_url(res) if res.kind != "registry" else None
        destination_type = "endpoint" if ep_url else "url"
        value = link.url if link is not None else "(no valid HTTP(S) link)"
        lines.append(_kv(destination_type, value, link=link))
        if ep_url and ep_url != res.artifact.url:
            lines.append(_kv("card", res.artifact.url or "(inline data)"))
        if res.description:
            lines.append(Text(""))
            lines.extend(_wrap_lines(res.description))
            lines.append(Text(""))
        lines.append(_kv("kind", kind_badge_label(res.kind)))
        lines.append(_kv("origin", party_words(res)))
        if res.publisher:
            lines.append(_kv("publisher", f"{res.publisher} (self-declared)"))
        if res.identifier:
            lines.append(_kv("id", res.identifier))
        if res.version:
            lines.append(_kv("version", res.version))
        if res.score is not None:
            lines.append(_kv("score", f"{res.score:.2f}"))
        parent_card_name = (res.metadata or {}).get("parent_card_name")
        if isinstance(parent_card_name, str) and parent_card_name:
            lines.append(_kv("server group", parent_card_name))
        digest_slot = "state.fail" if res.digest_state == "invalid" else "muted"
        lines.append(_kv("integrity", _digest_short(res), slot=digest_slot))
        if res.auth_hint == "oauth":
            lines.append(_kv("auth", "OAuth — browser sign-in on connect"))
        elif res.auth_hint == "key":
            lines.append(_kv("auth", "needs an API key header — set via /connect --auth"))
        for src in provenance_words(res):
            lines.append(_kv("found via", src))
        if node.role == "item" and self._also_in_registry(res):
            lines.append(_kv("also in", "registry results"))
        if state := self._state_text(res):
            lines.append(_kv("state", state, slot="state.ok_tick"))
        if node.children:
            lines.append(Text(""))
            lines.append(Text(f"additional endpoints ({len(node.children)}):", style=muted))
            lines.extend(self._preview_bullet_lines(node.children, limit=8))
        for diag in res.diagnostics:
            lines.append(_kv(diag.level, diag.message, slot="state.warn_dim"))
        if not res.is_actionable:
            reason = "digest mismatch" if res.digest_state == "invalid" else "not supported here"
            lines.append(_kv("actions", f"none — {reason}", slot="state.fail_dim"))
        else:
            action_parts = [f"{h.key} {h.verb}" for h in self._row_actions(node)]
            if node.fold_key:
                fold_verb = (
                    f"space / → expand {node.child_count} endpoints"
                    if node.folded_state is True
                    else "space / ← fold endpoints"
                )
                action_parts.append(fold_verb)
            verbs = " · ".join(action_parts)
            if verbs:
                lines.append(Text(""))
                lines.append(Text(verbs, style=muted))
        return SheetDetail(
            lines=tuple(lines),
            title=sanitize_display_text(res.name, preserve_newlines=False),
            meta=kind_badge_label(res.kind),
            scroll=self._detail_scroll,
            keep_at_narrow=oauth_active,
            selectable=not oauth_active,
        )

    def _row_actions(self, node: _Node | None) -> list[SheetHint]:
        actions = [action_hint("ctrl+y", "copy link")] if self._node_link(node) else []
        res = node.resource if node is not None else None
        if res is None or not res.is_actionable:
            return actions
        callbacks = self._top_page().actions
        if res.kind == "mcp":
            if self._connected_state(res) is not None:
                actions.append(action_hint("o", "open in /mcp"))
            elif callbacks.connect_mcp_fn is not None:
                actions.append(action_hint("c", "connect"))
                actions.append(action_hint("e", "edit url"))
            actions.append(action_hint("a", "add to draft"))
        elif res.kind == "skill":
            if callbacks.use_skill_fn is not None:
                actions.append(action_hint("u", "use once"))
            if callbacks.install_skill_fn is not None and self._installed_state(res) is None:
                actions.append(action_hint("i", "install"))
        elif res.kind == "doc":
            actions.append(action_hint("r", "ref (no fetch)"))
            if callbacks.fetch_doc_fn is not None:
                actions.append(action_hint("a", "insert content"))
        elif res.kind == "a2a":
            actions.append(action_hint("a", "/a2a connect draft"))
        return actions

    def _in_search_view(self) -> bool:
        page = self._top_page()
        return page.kind == "registry" or (page is self._root and self._scope != "site")

    def _should_enter_trigger_search(self, nodes: Sequence[_Node], node: _Node | None) -> bool:
        search = self._active_search()
        query = self._query.strip()
        if (
            self._focus != "filter"
            or not query
            or search is None
            or self._is_live(search.target)
            or (search.searched and search.query == query)
        ):
            return False
        if self._in_search_view() or (node is not None and node.role == "search"):
            return True
        return not any(n.role in ("item", "preset") for n in nodes)

    def _enter_verb(self, node: _Node | None, nodes: Sequence[_Node] = ()) -> str | None:
        search = self._active_search()
        if search is not None and self._should_enter_trigger_search(nodes, node):
            return f"search {search.target.host or search.target.display}"
        if node is None:
            return None
        if node.role == "preset":
            return "open"
        if node.role == "section":
            return "unfold" if node.key in self._top_page().folded else "fold"
        if node.role == "more_sec":
            return "show all"
        if node.role == "search":
            return "search" if (self._in_search_view() or self._query.strip()) else "open search"
        if node.role == "more":
            return "more"
        if node.role == "referrals":
            return "list registries"
        res = node.resource
        if res is None:
            return None
        if res.kind == "catalog":
            return "open"
        if res.kind == "registry":
            return "search here"
        if res.kind == "skill":
            return "read SKILL.md"
        if res.kind == "doc":
            return "preview"
        return "inspect"

    def _oauth_detail_lines(self, pending: _PendingConnect) -> list[Text]:
        out: list[Text] = []
        if link := pending.auth_link:
            out.append(terminal_url_link(link, "Authorize"))
            out.append(Text("Follow in terminal or ctrl+y copy link", style=resolve_style("muted")))
        if pending.callback_uri:
            out.extend(
                _wrap_lines(
                    "If the browser cannot reach the listener, paste the redirect URL here.",
                    slot="muted",
                )
            )
        elif pending.status:
            out.extend(_wrap_lines(pending.status, slot="muted"))
        return out

    def _oauth_copy_actions(self, pending: _PendingConnect) -> tuple[SheetHint, ...]:
        return (action_hint("ctrl+y", "copy link"),) if pending.auth_link else ()

    def _hints(self, node: _Node | None) -> tuple[SheetHint, ...]:
        if self._armed_install is not None:
            return (enter_hint("confirm install"), esc_hint("cancel"))
        if self._pending_disclosure is not None:
            return (enter_hint("confirm send"), esc_hint("cancel"))
        pending = self._pending_connect
        if pending is not None and pending.oauth_started:
            return (
                *self._oauth_copy_actions(pending),
                move_hint(),
                esc_hint("cancel" if not self._query else "clear"),
            )
        nodes = self._build_nodes()
        items: list[SheetHint] = [move_hint()]
        if (verb := self._enter_verb(node, nodes)) is not None:
            items.append(enter_hint(verb))
        if node is not None and node.fold_key:
            items.append(
                action_hint(
                    "space",
                    "endpoints" if node.folded_state is True else "fold",
                )
            )
        items.extend(self._row_actions(node))
        if self._top_page().actions.stream_site_fn is not None:
            items.append(action_hint("g", "go to url", priority=2))
        if len(self._scope_cycle()) > 1 and self._at_root():
            items.append(action_hint("ctrl+t", "scope", priority=2))
        if pending is not None and not self._query:
            items.append(esc_hint("cancel"))
        else:
            items.append(
                esc_step_hint(
                    has_query=bool(self._query),
                    in_subview=not self._at_root() or self._root_has_parent(),
                )
            )
        return tuple(items)

    def _root_has_parent(self) -> bool:
        snap = self._root.snapshot
        return bool(snap is not None and snap.parent_site_url and self._scope == "site")

    def _page_mode_label(self) -> str:
        page = self._top_page()
        if page.kind == "registry" or (page is self._root and self._scope != "site"):
            return "ARD /search"
        if page.kind == "catalog":
            return "ai-catalog"
        snap = page.snapshot
        if snap is not None and len(snap.probes) <= 2:
            direct_kinds = {s.kind for s in snap.sources if s.method == "direct"}
            if "ai_catalog" in direct_kinds:
                return "ai-catalog"
            if "ard_manifest" in direct_kinds:
                return "ard manifest"
        return "site"

    def _summary(self) -> str:
        parts: list[str] = []
        if notice := self._active_actions().private_notice:
            parts.append(f"⚠ {notice}")
        page = self._top_page()
        mode_label = self._page_mode_label()
        prefix = "scope" if page is self._root and mode_label == "site" else "mode"
        parts.append(f"{prefix}: {mode_label}")
        if page.kind == "site" and (page is not self._root or self._scope == "site"):
            if page.snapshot is not None and page.snapshot.probes:
                done = sum(1 for p in page.snapshot.probes if p.status != "running")
                parts.append(f"{done}/{len(page.snapshot.probes)} probes")
            elif page.loading:
                parts.append("probing…")
        if self._contacted:
            shown_hosts = (
                f"{self._contacted[0]} +{len(self._contacted) - 1}"
                if len(self._contacted) > 1
                else self._contacted[0]
            )
            parts.append(f"talked to: {shown_hosts}")
        return " · ".join(parts)

    def _title(self) -> str:
        crumbs = [view.label for view in self._views if isinstance(view, _Page)]
        return "discover · " + " › ".join(crumbs)

    def _tabs(self) -> tuple[SheetTab, ...]:
        page = self._top_page()
        featured = self._featured(page) if page.kind in ("site", "catalog") else []
        search = self._active_search()
        hits = list(search.results) if search is not None else []
        tabs: list[SheetTab] = []
        for key, label, kinds in _KIND_TABS:
            count = sum(1 for r in [*featured, *hits] if not kinds or r.kind in kinds)
            tabs.append(SheetTab(label=label, key=key, badge=str(count) if count else ""))
        return tuple(tabs)

    def _query_label(self) -> str:
        return "search" if self._in_search_view() else "filter"

    def _placeholder(self) -> str:
        search = self._active_search()
        page = self._top_page()
        if self._in_search_view() and search is not None:
            host = search.target.host or search.target.display
            if self._is_live(search.target):
                return f"{host} (live external /search)…"
            return f"{host} — ⏎ sends external POST /search…"
        if search is not None and self._is_live(search.target):
            host = search.target.host or search.target.display
            return f"{page.label} (local) · live search {host}…"
        go_hint = " · g go to URL" if self._top_page().actions.stream_site_fn is not None else ""
        return f"{page.label} (local){go_hint}…"

    def _reader_lines(self, reader: _Reader) -> list[Text]:
        text_s = resolve_style("text")
        cleaned = sanitize_display_text(reader.text, preserve_newlines=True)
        lines = [Text(ln.rstrip(), style=text_s) for ln in cleaned.splitlines()] or [
            Text("(empty)", style=resolve_style("muted"))
        ]
        if self._reader_width is not None:
            return [part for line in lines for part in _wrap_cell_text(line, self._reader_width)]
        return lines

    def frame(self) -> SheetFrame:
        glyphs = resolve_glyph_set()
        top = self._views[-1]
        if isinstance(top, _Reader):
            lines = self._reader_lines(top)
            top.scroll = max(0, min(max(0, len(lines) - 1), top.scroll))
            return SheetFrame(
                title=f"{self._title()} › {top.title}",
                summary=f"{top.meta} · {len(lines)} lines",
                rows=(),
                cursor=-1,
                detail=SheetDetail(lines=tuple(lines), scroll=top.scroll, keep_at_narrow=True),
                tall=True,
                fill_height=True,
                status=self._status,
                status_kind=self._status_kind,
                hints=(
                    scroll_hint(full_pane=True, priority=PRIO_NAV),
                    action_hint("ctrl+y", "copy"),
                    esc_hint("back"),
                ),
                empty_message="",
            )

        page = self._top_page()
        nodes = self._build_nodes()
        cursor = self._resolve_cursor(nodes)
        cur = nodes[cursor] if nodes else None
        rows = tuple(self._to_row(n, glyphs, page) for n in nodes)
        status, status_kind = self._status, self._status_kind
        if not status and self._pending_connect is not None:
            pending = self._pending_connect
            status = pending.status
            status_kind = "warning" if pending.auth_link else "info"
        if self._edit is not None:
            edit = self._edit
            if _origin_of(edit.buf.strip()) not in ("", _origin_of(edit.original_url)):
                status, status_kind = (
                    "origin changed — card headers will be dropped on origin change",
                    "warning",
                )
            return SheetFrame(
                title=f"{self._title()} › edit endpoint",
                summary=sanitize_display_text(edit.resource.name, preserve_newlines=False),
                rows=rows,
                cursor=cursor,
                input_value=(edit.buf, edit.caret),
                input_placeholder="https://host/mcp",
                status=status,
                status_kind=status_kind,
                hints=(enter_hint("connect"), action_hint("ctrl+u", "clear"), esc_hint("cancel")),
                detail=self._detail(cur, page),
                tall=True,
                fill_height=True,
            )
        if self._goto is not None:
            goto = self._goto
            return SheetFrame(
                title=f"{self._title()} › go to url",
                summary="site · ai-catalog · ard · /search",
                rows=rows,
                cursor=cursor,
                query=goto.buf,
                query_label="go to",
                query_placeholder="enter URL / domain, or pick an endpoint below…",
                status=status,
                status_kind=status_kind,
                hints=(
                    enter_hint("open"),
                    move_hint(),
                    action_hint("ctrl+u", "clear"),
                    esc_hint("cancel"),
                ),
                empty_message="press ⏎ to open the entered URL",
                detail=self._detail(cur, page),
                tall=True,
                fill_height=True,
                enter_inspects=True,
            )
        search = self._active_search()
        echo = self._search_echo(search) if search is not None and search.searched else None
        if page.loading and not rows:
            empty = f"inspecting {page.label}…"
        elif page.error:
            empty = f"inspection failed: {page.error}"
        else:
            empty = "nothing found — try ctrl+t to change scope" if self._at_root() else "(empty)"
        pending = self._pending_connect
        if pending is not None and pending.oauth_started:
            actions = self._oauth_copy_actions(pending)
        else:
            actions = tuple(self._row_actions(cur))
        detail = self._detail(cur, page)
        link_line = None
        if self._reader_width is not None and detail is not None and not detail.keep_at_narrow:
            if link := self._node_link(cur):
                # Keep the destination visible even when the detail pane is hidden.
                link_line = terminal_url_link(link, "Link")
                detail = None
        return SheetFrame(
            title=self._title(),
            summary=self._summary(),
            rows=rows,
            cursor=cursor,
            query=self._query,
            query_placeholder=self._placeholder(),
            query_label=self._query_label(),
            status=status,
            status_kind=status_kind,
            hints=self._hints(cur),
            empty_message=empty,
            tabs=self._tabs(),
            active_tab=self._kind_idx,
            detail=detail,
            link_line=link_line,
            echo=echo or None,
            tall=True,
            fill_height=True,
            compact_actions=actions,
            enter_inspects=True,
        )

    # ------------------------------------------------------------------
    # Navigation actions
    # ------------------------------------------------------------------

    def _push_page(self, page: _Page) -> None:
        self._bump_gen()
        current = self._top_page()
        current.saved_query = self._query
        current.saved_cursor_key = self._cursor_key
        self._views.append(page)
        self._cursor_key = None
        self._detail_scroll = 0

    def _pop_view(self) -> None:
        popped = self._views.pop()
        if isinstance(popped, _Page):
            self._bump_gen()
            below = self._top_page()
            self._query = below.saved_query
            self._cursor_key = below.saved_cursor_key
            self._focus = "list"
        self._detail_scroll = 0

    def _go_to_parent_site(self) -> SheetStep[DiscoverySheetResult | None]:
        snap = self._root.snapshot
        assert snap is not None and snap.parent_site_url
        parent = snap.parent_site_url
        self._bump_gen()
        self._target_url = parent
        self._views = [
            _Page(
                kind="site",
                label=url_host(parent) or parent,
                url=parent,
                loading=True,
                site_origin=_origin_of(parent),
                actions=self._root.actions.for_url(parent),
            )
        ]
        self._cursor_key = None
        root = self._root
        if self._top_page().actions.stream_site_fn is None:
            root.loading = False
            return SheetStep()

        async def _stream() -> None:
            await self._consume_stream(root)

        return SheetStep(effect=_stream)

    def _cycle_scope(self) -> SheetStep[DiscoverySheetResult | None]:
        if not self._at_root():
            self._set_status("esc back to the storefront to change scope")
            return SheetStep()
        cycle = self._scope_cycle()
        if len(cycle) <= 1:
            self._set_status("no other scope available")
            return SheetStep()
        current = (
            self._scope,
            self._configured_idx if self._scope == "configured_registries" else 0,
        )
        idx = cycle.index(current) if current in cycle else -1
        self._bump_gen()
        self._scope, nxt = cycle[(idx + 1) % len(cycle)]
        if self._scope == "configured_registries":
            self._configured_idx = nxt
        self._cursor_key = None
        self._pending_disclosure = None
        search = self._active_search()
        label = (
            search.target.display
            if search is not None and self._scope != "site"
            else self._root.label
        )
        self._set_status(f"scope: {label}")
        query = self._query.strip()
        if (
            search is not None
            and self._is_live(search.target)
            and len(query) >= MIN_LIVE_QUERY_CHARS
        ):
            if not search.searched or search.query != query:
                return self._debounced_search(search, query)
        return SheetStep()

    def _drill_catalog(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        depth = sum(1 for v in self._views if isinstance(v, _Page) and v.kind == "catalog") + 1
        if depth > MAX_CATALOG_DEPTH:
            self._set_status(
                f"nested catalog limit ({MAX_CATALOG_DEPTH} levels) reached — open with /discover <url>",
                "warning",
            )
            return SheetStep()
        visited = frozenset(v.url for v in self._views if isinstance(v, _Page) and v.url)
        if res.artifact.url and res.artifact.url in visited:
            self._set_status("catalog already open in this path (cycle)", "warning")
            return SheetStep()
        source = self._top_page()
        actions = self._resource_actions(res)
        fn = actions.load_nested_catalog_fn
        if fn is None:
            self._set_status("catalog drill-in unavailable", "warning")
            return SheetStep()
        name = sanitize_display_text(res.name, preserve_newlines=False)
        self._set_status(f"loading {name}…")

        async def _load() -> None:
            snap = await fn(res, depth, visited)
            if self._top_page() is not source:
                return
            for origin in snap.origins_contacted:
                self._record_contact(origin)
            self._push_page(
                _Page(
                    kind="catalog",
                    actions=actions.for_url(snap.target),
                    site_origin=source.site_origin,
                    label=f"catalog: {name}",
                    url=res.artifact.url,
                    snapshot=snap,
                    depth=depth,
                )
            )
            self._query = ""
            self._set_status("")

        return SheetStep(effect=_load)

    def _push_registry_target(
        self, target: DiscoveryRegistryTarget, *, actions: DiscoveryActions | None = None
    ) -> SheetStep[DiscoverySheetResult | None]:
        query = self._query.strip() if actions is None else ""
        search = self._search_for(target) if actions is None else _RegistrySearch(target)
        self._push_page(
            _Page(
                kind="registry",
                actions=actions or self._active_actions().for_registry(target),
                site_origin=_origin_of(target.url) if actions else self._top_page().site_origin,
                label=f"registry: {target.host or target.display}",
                url=target.url,
                registry=search,
            )
        )
        self._query = query
        self._focus = "filter"
        if query and (not search.searched or search.query != query):
            return self._request_search(search, query)
        return SheetStep()

    def _push_registry(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        target = _registry_target_from_resource(res, self._top_page().site_origin)
        if target is None:
            self._set_status("registry has no usable search endpoint", "warning")
            return SheetStep()
        return self._push_registry_target(target)

    def _resolve_preset_alias(self, raw: str) -> DiscoveryEndpointPreset | None:
        key = raw.strip().casefold().removeprefix("https://").removeprefix("http://").rstrip("/")
        if not key:
            return None
        for preset in self._preset_endpoints:
            candidates = {
                preset.label.casefold(),
                preset.url.casefold().removeprefix("https://").removeprefix("http://").rstrip("/"),
                *(a.casefold() for a in preset.aliases),
            }
            if key in candidates:
                return preset
        return None

    def _navigate_to_url(
        self, raw_url: str, *, label: str = ""
    ) -> SheetStep[DiscoverySheetResult | None]:
        preset = self._resolve_preset_alias(raw_url)
        if preset is not None:
            raw_url = preset.url
            label = label or preset.label
        try:
            url = normalize_discovery_url(raw_url)
        except ValueError as exc:
            self._set_status(f"invalid URL: {exc}", "warning")
            return SheetStep()
        resolve_actions = self._navigate_actions_fn
        if resolve_actions is None:
            return self._open_url_page(url, label, self._active_actions().for_url(url))

        gen = self._bump_gen()

        async def _navigate() -> None:
            actions = await resolve_actions(url)
            if gen != self._search_gen:
                return
            step = self._open_url_page(url, label, actions)
            if step.effect:
                await step.effect()

        return SheetStep(effect=_navigate)

    def _open_url_page(
        self, url: str, label: str, actions: DiscoveryActions
    ) -> SheetStep[DiscoverySheetResult | None]:
        if urlsplit(url).path.rstrip("/").endswith("/search"):
            reg_url = normalize_registry_search_url(url)
            target = DiscoveryRegistryTarget(
                url=reg_url,
                label=label or url_host(reg_url),
                user_configured=True,
            )
            return self._push_registry_target(target, actions=actions)
        if actions.stream_site_fn is None:
            self._set_status("site inspection unavailable here", "warning")
            return SheetStep()
        cur_page = self._top_page()
        if (
            cur_page.kind == "site"
            and cur_page.url
            and normalized_url(cur_page.url) == normalized_url(url)
            and (cur_page is not self._root or self._scope == "site")
        ):
            self._set_status(f"already viewing {label or url_host(url)}")
            return SheetStep()
        page_label = label or url_host(url) or url
        next_page = _Page(
            kind="site",
            label=page_label,
            url=url,
            loading=True,
            actions=actions,
            site_origin=_origin_of(url),
        )
        self._push_page(next_page)
        self._query = ""
        self._focus = "list"
        self._set_status(f"inspecting {page_label}…")

        async def _stream() -> None:
            await self._consume_stream(next_page)

        return SheetStep(effect=_stream)

    def _handle_goto(self, event: InputEvent) -> SheetStep[DiscoverySheetResult | None]:
        goto = self._goto
        assert goto is not None
        if isinstance(event, (TextEvent, PasteEvent)):
            text = "".join(ch for ch in " ".join(event.text.splitlines()) if ch.isprintable())
            goto.buf = goto.buf[: goto.caret] + text + goto.buf[goto.caret :]
            goto.caret += len(text)
            self._cursor_key = None
            return SheetStep()
        name = event.name
        if name == "ctrl_c":
            return self._close()
        if name == "escape":
            self._goto = None
            return SheetStep()
        nodes = self._build_nodes()
        self._resolve_cursor(nodes)
        if self._nav.handle_nav_key(name, len(nodes), row_index=event.row_index):
            if nodes:
                self._cursor_key = nodes[self._cursor].key
            return SheetStep()
        if name == "enter":
            raw = goto.buf.strip()
            cur = self._current_node(nodes)
            if not raw and cur is not None and cur.preset is not None:
                self._goto = None
                return self._navigate_to_url(cur.preset.url, label=cur.preset.label)
            if not raw:
                self._set_status("enter a URL or select an endpoint below", "warning")
                return SheetStep()
            self._goto = None
            return self._navigate_to_url(raw)
        edited = apply_single_line_edit_key(
            goto.buf, goto.caret, name, clear_all_at_zero_ctrl_u=True
        )
        if edited is not None:
            goto.buf, goto.caret, _ = edited
            self._cursor_key = None
        return SheetStep()

    def _open_reader(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        name = sanitize_display_text(res.name, preserve_newlines=False)
        url = res.artifact.url or ""
        direct_mcp = res.kind == "mcp" and res.artifact.inline_data is None and not is_mcp_card(res)
        if (
            res.artifact.inline_data is not None
            or direct_mcp
            or res.kind == "plugin"
            or not res.is_actionable
        ):
            if res.artifact.inline_data is not None:
                text = json.dumps(
                    dict(res.artifact.inline_data), indent=2, ensure_ascii=False, default=str
                )
            else:
                text = "\n".join(
                    [res.description or "", "", f"url: {url}", f"integrity: {_digest_short(res)}"]
                )
            self._views.append(
                _Reader(
                    title=name,
                    meta=kind_badge_label(res.kind),
                    text=text,
                    copy_text=text,
                    copy_label=f"{name} content",
                )
            )
            return SheetStep()
        fn = self._resource_actions(res).load_reader_fn
        if fn is None:
            self._set_status("preview unavailable", "warning")
            return SheetStep()
        self._set_status(f"loading {name}…")

        async def _load() -> None:
            text = await fn(res)
            if res.kind == "mcp" or res.kind == "a2a":
                try:
                    text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
                except ValueError:
                    pass
            title = "SKILL.md" if res.kind == "skill" else name
            self._views.append(
                _Reader(
                    title=f"{name} · {title}" if title != name else name,
                    meta=kind_badge_label(res.kind),
                    text=text,
                    copy_text=text,
                    copy_label=f"{name} content",
                )
            )
            self._set_status("")

        return SheetStep(effect=_load)

    def _copy(self, text: str, label: str) -> SheetStep[DiscoverySheetResult | None]:
        if not text:
            self._set_status("nothing to copy")
            return SheetStep()
        if self._copy_fn is not None:
            ok, msg = self._copy_fn(text, label)
        else:
            ok, msg = copy_text_with_fallback_file(text, label=label)
        self._set_status(msg, "info" if ok or msg.startswith("saved to ") else "error")
        return SheetStep()

    def _result(
        self, *, buffer_prefill: str | None = None, open_mcp_inspector: bool = False
    ) -> DiscoverySheetResult:
        return DiscoverySheetResult(
            buffer_prefill=buffer_prefill,
            open_mcp_inspector=open_mcp_inspector,
            connected_servers=tuple(self._connected_order),
            installed_skills=tuple(self._installed_order),
        )

    def _cancel_pending_connect(self, *, announce: bool = True) -> bool:
        pending = self._pending_connect
        if pending is None:
            return False
        self._pending_connect = None
        if pending.task is not None and not pending.task.done():
            pending.task.cancel()
        if announce:
            self._set_status(f"cancelled connection to {pending.name}")
        return True

    def _copy_link(self, link: SafeHttpUrlInfo | None) -> SheetStep[DiscoverySheetResult | None]:
        if link is None:
            self._set_status("no valid HTTP(S) link to copy", "warning")
            return SheetStep()
        try:
            copied = self._copy_link_fn(link.url)
        except Exception:
            copied = False
        if copied:
            self._set_status("copied link")
        else:
            self._set_status("could not copy link — use your terminal’s link action", "warning")
        return SheetStep()

    def _deliver_oauth_paste(
        self, pending: _PendingConnect, pasted: str
    ) -> SheetStep[DiscoverySheetResult | None]:
        callback_uri = pending.callback_uri
        if callback_uri is None:
            self._set_status("not ready to accept an OAuth callback here", "warning")
            return SheetStep()
        if pending.delivering_callback:
            self._set_status("delivering OAuth callback…")
            return SheetStep()
        candidate = parse_safe_http_url(pasted.strip(" \t\r\n"))
        if candidate is None or not callback_uri_matches_expected(candidate.url, callback_uri):
            self._set_status("OAuth callback URL does not match the expected redirect", "error")
            return SheetStep()
        redirected = urlsplit(candidate.url)
        if redirected.fragment:
            self._set_status("OAuth callback URL does not match the expected redirect", "error")
            return SheetStep()
        try:
            extract_oauth_callback_params(candidate.url)
        except RuntimeError:
            self._set_status("invalid OAuth callback URL", "error")
            return SheetStep()
        pending.delivering_callback = True
        self._set_status("delivering OAuth callback…")

        async def _deliver() -> None:
            try:
                if self._pending_connect is not pending or pending.callback_uri != callback_uri:
                    return
                try:
                    delivered = await asyncio.to_thread(
                        _deliver_loopback_callback, callback_uri, redirected.query
                    )
                except Exception:
                    delivered = False
                if self._pending_connect is pending and pending.callback_uri == callback_uri:
                    if delivered:
                        pending.callback_uri = None
                        pending.status = "OAuth callback sent — finishing connection…"
                        self._set_status(pending.status)
                    else:
                        self._set_status(
                            "could not deliver OAuth callback — paste again to retry", "error"
                        )
            finally:
                pending.delivering_callback = False

        return SheetStep(effect=_deliver)

    def _close(self) -> SheetStep[DiscoverySheetResult | None]:
        self._cancel_pending_connect(announce=False)
        self._bump_gen()
        if self._connected_order or self._installed_order:
            return SheetStep(done=True, result=self._result())
        return SheetStep(done=True, result=None)

    # ------------------------------------------------------------------
    # Resource actions
    # ------------------------------------------------------------------

    def _connect(
        self, res: DiscoveredResource, edited_url: str | None
    ) -> SheetStep[DiscoverySheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        fn = self._resource_actions(res).connect_mcp_fn
        if fn is None:
            self._set_status("connect unavailable here", "warning")
            return SheetStep()
        if self._connected_state(res) is not None and edited_url is None:
            self._set_status(f"{res.name} is already connected · o open in /mcp")
            return SheetStep()
        self._cancel_pending_connect(announce=False)
        clean_name = sanitize_display_text(res.name, preserve_newlines=False)
        pending = _PendingConnect(
            resource_id=res.resource_id,
            name=clean_name,
            status=f"connecting {clean_name}…",
        )
        self._pending_connect = pending
        self._set_status(pending.status)

        def _on_status(msg: str) -> None:
            if (
                self._pending_connect is pending
                and not pending.oauth_started
                and res.auth_hint != "oauth"
            ):
                pending.status = sanitize_display_text(msg, preserve_newlines=False)
                self._set_status(pending.status)
                self._redraw()

        def _on_oauth_status(
            phase: Literal["callback_received", "wait_end", "oauth_error"],
        ) -> None:
            if self._pending_connect is not pending:
                return
            pending.oauth_started = True
            pending.callback_uri = None
            if phase == "callback_received":
                pending.auth_link = None
                pending.status = "OAuth approved — completing token exchange…"
            elif phase == "oauth_error":
                pending.auth_link = None
                pending.status = "OAuth authorization failed"
            self._status = ""
            self._redraw()

        def _on_oauth_url(url: str) -> None:
            if self._pending_connect is not pending:
                return
            pending.oauth_started = True
            pending.auth_link = parse_safe_http_url(url)
            pending.status = (
                "authorize in your browser — follow the terminal link or ctrl+y copy"
                if pending.auth_link
                else "invalid OAuth authorization link"
            )
            self._detail_scroll = 0
            self._status = ""
            self._redraw()

        def _on_callback_wait(callback_uri: str | None) -> None:
            if self._pending_connect is not pending:
                return
            pending.oauth_started = True
            pending.callback_uri = _loopback_callback_uri(callback_uri)
            if pending.auth_link is not None:
                pending.status = "waiting for OAuth authorization"
            elif pending.callback_uri is not None:
                pending.status = "paste the OAuth redirect URL here"
            self._status = ""
            self._redraw()

        reporter = DiscoveryConnectReporter(
            on_status=_on_status,
            on_oauth_url=_on_oauth_url,
            on_callback_wait=_on_callback_wait,
            on_oauth_status=_on_oauth_status,
        )
        try:
            accepts_reporter = len(inspect.signature(fn).parameters) >= 3
        except (TypeError, ValueError):
            accepts_reporter = False

        async def _do() -> None:
            pending.task = asyncio.current_task()
            try:
                outcome = (
                    await fn(res, edited_url, reporter)
                    if accepts_reporter
                    else await fn(res, edited_url)
                )
            except Exception:
                # Don't pass runtime/provider exceptions to the sheet host.
                if self._pending_connect is pending:
                    self._set_status("connection failed", "error")
                return
            finally:
                if self._pending_connect is pending:
                    self._pending_connect = None
            oauth = pending.oauth_started or res.auth_hint == "oauth"
            if outcome.ok:
                server = outcome.name or res.name
                self._connected[res.resource_id] = (server, outcome.tool_count)
                if server not in self._connected_order:
                    self._connected_order.append(server)
                tools = f" · {outcome.tool_count} tools" if outcome.tool_count is not None else ""
                message = f"connected {server}{tools} · o open in /mcp"
                self._set_status(message if oauth else outcome.message or message)
            else:
                message = f"failed to connect {clean_name}"
                self._set_status(message if oauth else outcome.message or message, "error")

        return SheetStep(effect=_do)

    def _start_edit(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        if self._top_page().actions.connect_mcp_fn is None:
            self._set_status("connect unavailable here", "warning")
            return SheetStep()
        endpoint = ""
        meta = res.metadata or {}
        for key in ("endpoint_url", "endpoint", "url"):
            value = meta.get(key)
            if isinstance(value, str) and value.startswith(("http://", "https://")):
                endpoint = value
                break
        endpoint = endpoint or res.artifact.url or ""
        self._edit = _UrlEdit(
            resource=res, original_url=endpoint, buf=endpoint, caret=len(endpoint)
        )
        return SheetStep()

    def _handle_edit(self, event: InputEvent) -> SheetStep[DiscoverySheetResult | None]:
        edit = self._edit
        assert edit is not None
        if isinstance(event, (TextEvent, PasteEvent)):
            text = "".join(ch for ch in " ".join(event.text.splitlines()) if ch.isprintable())
            edit.buf = edit.buf[: edit.caret] + text + edit.buf[edit.caret :]
            edit.caret += len(text)
            return SheetStep()
        name = event.name
        if name == "ctrl_c":
            return self._close()
        if name == "escape":
            self._edit = None
            self._set_status("edit cancelled")
            return SheetStep()
        if name == "enter":
            url = edit.buf.strip()
            if safe_command_url(url) is None:
                self._set_status("enter an absolute http(s) URL", "warning")
                return SheetStep()
            self._edit = None
            current = self._current_node()
            if current is None or current.resource != edit.resource:
                self._set_status("endpoint changed — review before connecting", "warning")
                return SheetStep()
            return self._connect(edit.resource, url)
        edited = apply_single_line_edit_key(
            edit.buf, edit.caret, name, clear_all_at_zero_ctrl_u=True
        )
        if edited is not None:
            edit.buf, edit.caret, _ = edited
        return SheetStep()

    def _mcp_prefill(self, res: DiscoveredResource) -> str:
        lines = [f"Discovered MCP server: {clean_text(res.name)}"]
        if res.description:
            lines.append(f"Description: {' '.join(clean_text(res.description).split())}")
        if res.artifact.url:
            label = "Server card" if is_mcp_card(res) else "Endpoint"
            lines.append(f"{label}: {res.artifact.url}")
        lines.append(f"Origin: {party_words(res)} · {_digest_short(res)}")
        if res.artifact.inline_data is not None:
            body = json.dumps(dict(res.artifact.inline_data), indent=2, default=str)
            if len(body) > _INLINE_CARD_PREFILL_LIMIT:
                body = body[:_INLINE_CARD_PREFILL_LIMIT] + "\n…"
            fence = _code_fence(body)
            lines.extend(["", f"{fence}json", body, fence])
        return "\n".join(lines) + "\n"

    def _use_skill(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        fn = self._resource_actions(res).use_skill_fn
        if fn is None:
            self._set_status("use once unavailable", "warning")
            return SheetStep()
        self._set_status(f"loading {sanitize_display_text(res.name, preserve_newlines=False)}…")

        async def _do() -> None:
            prefill = await fn(res)
            self._finish(self._result(buffer_prefill=prefill))

        return SheetStep(effect=_do)

    def _arm_install(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        if self._top_page().actions.install_skill_fn is None:
            self._set_status("install unavailable", "warning")
            return SheetStep()
        if self._installed_state(res) is not None:
            self._set_status(f"{res.name} is already installed")
            return SheetStep()
        self._armed_install = res
        dest = f" to {self._install_target_display}" if self._install_target_display else ""
        self._set_status(
            f"install '{res.name}'{dest} · {_digest_short(res)} — press i/⏎ to confirm · esc cancel",
            "warning",
        )
        return SheetStep()

    def _install(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        fn = self._resource_actions(res).install_skill_fn
        assert fn is not None
        self._set_status(f"installing {sanitize_display_text(res.name, preserve_newlines=False)}…")

        async def _do() -> None:
            outcome = await fn(res)
            if outcome.ok:
                name = outcome.name or res.name
                self._installed[res.resource_id] = name
                if name not in self._installed_order:
                    self._installed_order.append(name)
                self._set_status(outcome.message or f"installed {name}")
            else:
                self._set_status(outcome.message or f"failed to install {res.name}", "error")

        return SheetStep(effect=_do)

    def _insert_doc(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        fn = self._resource_actions(res).fetch_doc_fn
        if fn is None:
            self._set_status("document fetch unavailable", "warning")
            return SheetStep()
        name = sanitize_display_text(res.name, preserve_newlines=False)
        self._set_status(f"fetching {name} (≤64 KiB)…")

        async def _do() -> None:
            content = await fn(res)
            fence = _code_fence(content)
            prefill = (
                f"Content of {name} ({res.artifact.url}):\n\n{fence}\n{content.rstrip()}\n{fence}\n"
            )
            self._finish(self._result(buffer_prefill=prefill))

        return SheetStep(effect=_do)

    def _a2a_prefill(self, res: DiscoveredResource) -> SheetStep[DiscoverySheetResult | None]:
        card_origin = _origin_of(res.artifact.url)
        endpoint = ""
        meta_url = (res.metadata or {}).get("url")
        if isinstance(meta_url, str) and card_origin and _origin_of(meta_url) == card_origin:
            endpoint = meta_url
        elif card_origin:
            endpoint = card_origin
        quoted = safe_command_url(endpoint)
        if quoted is None:
            self._set_status("agent card has no usable http(s) URL", "warning")
            return SheetStep()
        return SheetStep(done=True, result=self._result(buffer_prefill=f"/a2a connect {quoted}"))

    def _handle_shortcut(
        self, ch: str, node: _Node | None
    ) -> SheetStep[DiscoverySheetResult | None] | None:
        if ch == "/":
            self._focus = "filter"
            return SheetStep()
        if ch == "g" and self._top_page().actions.stream_site_fn is not None:
            self._goto = _GoToUrl()
            self._cursor_key = None
            return SheetStep()
        if node is None or node.resource is None:
            return None
        res = node.resource
        keys = {hint.key for hint in self._row_actions(node)}
        if ch not in keys:
            if ch in "ceauior" and not res.is_actionable and res.kind != "registry":
                self._set_status(
                    "digest mismatch — not actionable"
                    if res.digest_state == "invalid"
                    else "no actions for this item",
                    "warning",
                )
                return SheetStep()
            return None
        if self._guard_pending_verification():
            return SheetStep()
        if res.kind == "mcp":
            if ch == "c":
                return self._connect(res, None)
            if ch == "e":
                return self._start_edit(res)
            if ch == "a":
                return SheetStep(
                    done=True, result=self._result(buffer_prefill=self._mcp_prefill(res))
                )
            if ch == "o":
                return SheetStep(done=True, result=self._result(open_mcp_inspector=True))
        if res.kind == "skill":
            if ch == "u":
                return self._use_skill(res)
            if ch == "i":
                return self._arm_install(res)
        if res.kind == "doc":
            if ch == "r":
                url = res.artifact.url or ""
                name = clean_text(res.name)
                return SheetStep(
                    done=True, result=self._result(buffer_prefill=f"See {name}: {url}\n")
                )
            if ch == "a":
                return self._insert_doc(res)
        if res.kind == "a2a" and ch == "a":
            return self._a2a_prefill(res)
        return None

    def _on_enter(self, nodes: list[_Node]) -> SheetStep[DiscoverySheetResult | None]:
        search = self._active_search()
        query = self._query.strip()
        node = self._current_node(nodes)
        if search is not None and self._should_enter_trigger_search(nodes, node):
            return self._request_search(search, query)
        if node is None:
            return SheetStep()
        if node.role == "preset" and node.preset is not None:
            return self._navigate_to_url(node.preset.url, label=node.preset.label)
        page = self._top_page()
        if node.role == "section":
            page.folded.symmetric_difference_update({node.key})
            return SheetStep()
        if node.role == "more_sec":
            self._expand_more_section(node)
            return SheetStep()
        if node.role == "search":
            if search is not None and query:
                return self._request_search(search, query)
            if search is not None and not self._in_search_view():
                return self._push_registry_target(search.target)
            self._focus = "filter"
            self._set_status(
                f"type a query to search {search.target.display if search else 'the registry'}"
            )
            return SheetStep()
        if node.role == "more" and search is not None:
            return self._request_search(search, search.query, page=search.page + 1)
        if node.role == "referrals" and search is not None:
            self._push_page(
                _Page(
                    kind="referrals",
                    label="related registries",
                    actions=page.actions.for_registry(search.target),
                    site_origin=page.site_origin,
                    referrals=tuple(search.referrals),
                )
            )
            self._query = ""
            return SheetStep()
        res = node.resource
        if res is None:
            return SheetStep()
        if self._guard_pending_verification():
            return SheetStep()
        if res.digest_state == "invalid":
            self._set_status("digest mismatch — not actionable", "warning")
            return SheetStep()
        if res.kind == "catalog":
            return self._drill_catalog(res)
        if res.kind == "registry":
            return self._push_registry(res)
        if res.kind in _READER_KINDS or not res.is_actionable:
            return self._open_reader(res)
        return SheetStep()

    def _expand_more_section(self, node: _Node) -> None:
        page = self._top_page()
        page.expanded_sections.add(node.section)
        if node.children:
            self._cursor_key = f"item:{node.children[0].resource_id}"

    def _handle_tree_key(self, name: str, nodes: list[_Node]) -> bool:
        node = self._current_node(nodes)
        if node is None:
            return False
        page = self._top_page()
        if name == "right":
            if node.role in ("section", "search"):
                fold_key = "section:search" if node.role == "search" else node.key
                if fold_key in page.folded:
                    page.folded.discard(fold_key)
                    return True
                return False
            if node.role == "more_sec":
                self._expand_more_section(node)
                return True
            if node.fold_key and node.fold_key not in page.unfolded_cards:
                page.unfolded_cards.add(node.fold_key)
                return True
            return False
        # name == "left"
        if node.role in ("section", "search"):
            fold_key = "section:search" if node.role == "search" else node.key
            if fold_key not in page.folded:
                page.folded.add(fold_key)
                return True
            return False
        if node.fold_key and node.fold_key in page.unfolded_cards:
            page.unfolded_cards.discard(node.fold_key)
            return True
        if node.depth >= 2 and node.parent_key:
            for candidate in nodes:
                if candidate.key == node.parent_key and candidate.fold_key:
                    page.unfolded_cards.discard(candidate.fold_key)
                    break
            self._cursor_key = node.parent_key
            return True
        if node.section:
            active_search = self._active_search()
            sec_target = (
                f"search:{active_search.target.url}"
                if node.section == "search" and active_search is not None
                else f"section:{node.section}"
            )
            if any(candidate.key == sec_target for candidate in nodes):
                self._cursor_key = sec_target
                return True
        return False

    def _on_escape(self) -> SheetStep[DiscoverySheetResult | None]:
        if self._nav.clear_query():
            return self._on_query_changed()
        if self._cancel_pending_connect():
            return SheetStep()
        if not self._at_root():
            self._pop_view()
            return SheetStep()
        if self._root_has_parent():
            return self._go_to_parent_site()
        return self._close()

    # ------------------------------------------------------------------
    # Event dispatch
    # ------------------------------------------------------------------

    def _handle_reader(
        self, reader: _Reader, event: InputEvent
    ) -> SheetStep[DiscoverySheetResult | None]:
        if isinstance(event, TextEvent):
            if event.text == " ":
                reader.scroll += _DETAIL_PAGE_SCROLL
            elif event.text == "j":
                reader.scroll += 1
            elif event.text == "k":
                reader.scroll = max(0, reader.scroll - 1)
            elif event.text == "q":
                self._pop_view()
            return SheetStep()
        if not isinstance(event, KeyEvent):
            return SheetStep()
        name = event.name
        if name in ("ctrl_c", "ctrl_d"):
            return self._close()
        if name in ("escape", "left", "backspace"):
            self._pop_view()
            return SheetStep()
        if name == "ctrl_y":
            return self._copy(reader.copy_text, reader.copy_label)
        delta = {
            "down": 1,
            "ctrl_n": 1,
            "up": -1,
            "ctrl_p": -1,
            "pagedown": _DETAIL_PAGE_SCROLL,
            "pageup": -_DETAIL_PAGE_SCROLL,
            "space": _DETAIL_PAGE_SCROLL,
        }.get(name)
        if delta is None:
            delta = detail_scroll_delta(
                event, line_step=_DETAIL_SCROLL_STEP, page_step=_DETAIL_PAGE_SCROLL
            )
        if delta is not None:
            reader.scroll = max(0, reader.scroll + delta)
        elif name == "home":
            reader.scroll = 0
        elif name == "end":
            reader.scroll = max(0, len(self._reader_lines(reader)) - 1)
        return SheetStep()

    def handle(self, event: InputEvent) -> SheetStep[DiscoverySheetResult | None]:
        pending = self._pending_connect
        if isinstance(event, PasteEvent) and pending is not None:
            return self._deliver_oauth_paste(pending, event.text)
        top = self._views[-1]
        if isinstance(top, _Reader):
            self._status = ""
            return self._handle_reader(top, event)
        if self._edit is not None:
            return self._handle_edit(event)
        if self._goto is not None:
            self._status = ""
            return self._handle_goto(event)

        if self._armed_install is not None:
            if isinstance(event, KeyEvent) and event.name == "focus_row":
                return SheetStep()
            target = self._armed_install
            self._armed_install = None
            confirm = (isinstance(event, KeyEvent) and event.name == "enter") or (
                isinstance(event, TextEvent) and event.text.lower() in ("i", "y")
            )
            if confirm:
                current = self._current_node()
                if current is None or current.resource != target:
                    self._set_status("skill changed — review before installing", "warning")
                    return SheetStep()
                return self._install(target)
            if isinstance(event, KeyEvent) and event.name == "ctrl_c":
                return self._close()
            self._set_status("install cancelled")
            return SheetStep()

        if self._pending_disclosure is not None:
            if isinstance(event, KeyEvent) and event.name == "enter":
                return self._confirm_disclosure()
            self._pending_disclosure = None
            self._set_status("search not sent")
            if isinstance(event, KeyEvent) and event.name == "escape":
                return SheetStep()
        else:
            self._status = ""

        if isinstance(event, PasteEvent):
            pasted = " ".join(event.text.splitlines()).strip()
            if self._nav.append_query(pasted):
                return self._on_query_changed()
            return SheetStep()

        if isinstance(event, TextEvent):
            step: SheetStep[DiscoverySheetResult | None] = SheetStep()
            for ch in event.text:
                if ch == "?" and not self._query:
                    self._show_detail = not self._show_detail
                    continue
                if ch == " " and (not self._query or self._focus == "list"):
                    node = self._current_node()
                    if node is not None and node.role in ("section", "search"):
                        fold_key = "section:search" if node.role == "search" else node.key
                        self._top_page().folded.symmetric_difference_update({fold_key})
                    elif node is not None and node.role == "more_sec":
                        self._expand_more_section(node)
                    elif node is not None and node.fold_key:
                        self._top_page().unfolded_cards.symmetric_difference_update({node.fold_key})
                    else:
                        self._show_detail = not self._show_detail
                    continue
                if self._focus == "list" and len(event.text) == 1:
                    shortcut = self._handle_shortcut(ch, self._current_node())
                    if shortcut is not None:
                        return shortcut
                if ch.isprintable() and self._nav.append_query(ch):
                    step = self._on_query_changed()
            return step

        name = event.name
        if name in ("ctrl_c", "ctrl_d") and not (name == "ctrl_d" and self._query):
            return self._close()
        if name == "escape":
            return self._on_escape()
        if name == "ctrl_t":
            return self._cycle_scope()
        if name in ("tab", "shift_tab"):
            new_idx = step_tab_index(self._kind_idx, len(_KIND_TABS), name)
            if new_idx is not None:
                self._kind_idx = new_idx
                self._cursor_key = None
            return SheetStep()
        if name == "f1":
            self._show_detail = not self._show_detail
            return SheetStep()
        delta = detail_scroll_delta(
            event, line_step=_DETAIL_SCROLL_STEP, page_step=_DETAIL_PAGE_SCROLL
        )
        if delta is not None:
            self._detail_scroll = max(0, self._detail_scroll + delta)
            return SheetStep()
        nodes = self._build_nodes()
        self._resolve_cursor(nodes)
        if not self._query and name in ("left", "right") and self._handle_tree_key(name, nodes):
            return SheetStep()
        if self._nav.handle_nav_key(name, len(nodes), row_index=event.row_index):
            if nodes:
                self._cursor_key = nodes[self._cursor].key
            return SheetStep()
        handled, mutated = self._nav.handle_filter_key(name)
        if handled:
            return self._on_query_changed() if mutated else SheetStep()
        if name == "ctrl_y":
            if pending is not None and pending.oauth_started:
                return self._copy_link(pending.auth_link)
            return self._copy_link(self._node_link(self._current_node(nodes)))
        if name == "enter":
            return self._on_enter(nodes)
        return SheetStep()


__all__ = [
    "DiscoveryActionOutcome",
    "DiscoveryConnectReporter",
    "DiscoveryRegistryTarget",
    "DiscoverySheet",
    "DiscoverySheetResult",
]
