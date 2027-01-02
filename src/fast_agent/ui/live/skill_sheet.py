"""Interactive live bottom sheet for ``/skills`` (installed, available, registries)."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import frontmatter
from rich.text import Text

from fast_agent.marketplace.update_status import COMMON_UPDATE_STATUS_LABELS
from fast_agent.skills.source_resolver import MCP_REGISTRY_PREFIX
from fast_agent.ui.live.clipboard import copy_text_with_fallback_file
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
    is_space_event,
    step_tab_index,
)
from fast_agent.ui.live.styles import (
    GlyphSet,
    resolve_glyph_set,
    resolve_style,
    sanitize_display_text,
)
from fast_agent.ui.sheet_hints import (
    PRIO_NAV,
    action_hint,
    enter_hint,
    esc_hint,
    list_hints,
    scroll_hint,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from fast_agent.ui.skill_capabilities import (
        CatalogSkillEntry,
        CatalogSkillGroup,
        InstalledSkillEntry,
        InstalledSkillGroup,
        SkillCapabilityModel,
        SkillRegistryEntry,
        SkillTabKey,
    )

_LIST_PAGE_STEP = 8
_DETAIL_SCROLL_STEP = 3
_DETAIL_PAGE_SCROLL = 10
_TAB_SEQUENCE: tuple[SkillTabKey, ...] = ("installed", "available", "registries")
_DIRTY_STATUSES = frozenset({"local_modifications", "skipped_dirty"})


@dataclass(frozen=True, slots=True)
class SkillSheetResult:
    """Follow-up action returned when ``SkillCapabilitySheet`` finishes with a selection."""

    buffer_prefill: str | None = None
    message: str | None = None


@dataclass(frozen=True, slots=True)
class _SkillRowNode:
    """Internal flattened tree item for whichever tab is active."""

    row_id: str
    group_id: str
    is_group: bool
    installed_group: InstalledSkillGroup | None = None
    installed_entry: InstalledSkillEntry | None = None
    catalog_group: CatalogSkillGroup | None = None
    catalog_entry: CatalogSkillEntry | None = None
    registry_group_title: str | None = None
    registry_entry: SkillRegistryEntry | None = None
    child_count: int = 0


def _normalize_registry_input(raw_value: str) -> str:
    trimmed = raw_value.strip()
    if trimmed.startswith("mcp:") and not trimmed.startswith(MCP_REGISTRY_PREFIX):
        srv = trimmed[4:].strip()
        if srv:
            return f"{MCP_REGISTRY_PREFIX}{srv}"
    return trimmed


def _wrap_description_lines(text: str, *, width: int = 66, slot: str = "text") -> list[Text]:
    cleaned = sanitize_display_text(text, preserve_newlines=True).strip()
    if not cleaned:
        return []
    style = resolve_style(slot)
    out: list[Text] = []
    for idx, paragraph in enumerate(cleaned.splitlines()):
        if idx > 0 and not paragraph.strip():
            out.append(Text(""))
            continue
        stripped = paragraph.strip()
        if not stripped:
            continue
        for line in textwrap.wrap(stripped, width=width) or [stripped]:
            out.append(Text(line, style=style))
    return out


def _kv_line(key: str, value: str, *, value_slot: str = "text", key_width: int = 10) -> Text:
    row = Text()
    row.append(f"{key:<{key_width}} ", style=resolve_style("muted"))
    row.append(
        sanitize_display_text(value, preserve_newlines=False), style=resolve_style(value_slot)
    )
    return row


def _read_full_skill_markdown(entry: InstalledSkillEntry) -> list[str]:
    """Read full frontmatter-stripped ``SKILL.md`` from disk if available, else ``body_preview``."""
    if entry.is_live_mcp:
        return []
    raw_body = ""
    try:
        if entry.manifest_path.exists() and entry.manifest_path.is_file():
            raw_file = entry.manifest_path.read_text(encoding="utf-8")
            parsed = frontmatter.loads(raw_file.removeprefix("\ufeff"))
            raw_body = str(parsed.content or "")
    except Exception:
        raw_body = ""

    source_text = raw_body if raw_body.strip() else entry.body_preview
    cleaned = sanitize_display_text(source_text, preserve_newlines=True)
    lines = [ln.rstrip() for ln in cleaned.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _installed_trail(entry: InstalledSkillEntry) -> str:
    if entry.resource_dirs:
        short_dirs = ["refs" if d == "references" else d for d in entry.resource_dirs]
        return " · ".join(short_dirs)
    if entry.installed_revision and entry.installed_revision != "local":
        return f"@{entry.installed_revision}"
    return ""


class SkillCapabilitySheet(FilterListNavMixin):
    """Interactive three-tab capability sheet for ``/skills``."""

    def __init__(
        self,
        model: SkillCapabilityModel,
        *,
        initial_tab: SkillTabKey = "installed",
        initial_query: str = "",
        auto_check_updates: bool = False,
        fetch_catalog_fn: Callable[[], Awaitable[SkillCapabilityModel]] | None = None,
        install_skill_fn: (
            Callable[[CatalogSkillEntry], Awaitable[tuple[bool, SkillCapabilityModel | None, str]]]
            | None
        ) = None,
        remove_skill_fn: (
            Callable[
                [InstalledSkillEntry], Awaitable[tuple[bool, SkillCapabilityModel | None, str]]
            ]
            | None
        ) = None,
        check_updates_fn: (
            Callable[[], Awaitable[tuple[bool, SkillCapabilityModel | None, str]]] | None
        ) = None,
        apply_update_fn: (
            Callable[
                [InstalledSkillEntry | None, bool],
                Awaitable[tuple[bool, SkillCapabilityModel | None, str]],
            ]
            | None
        ) = None,
        set_registry_fn: (
            Callable[[str], Awaitable[tuple[bool, SkillCapabilityModel | None, str]]] | None
        ) = None,
        reload_fn: Callable[[], Awaitable[SkillCapabilityModel]] | None = None,
        copy_fn: Callable[[str, str], tuple[bool, str]] | None = None,
        stage_skill_fn: Callable[[InstalledSkillEntry], str] | None = None,
        fetch_mcp_skill_fn: (
            Callable[[InstalledSkillEntry], Awaitable[tuple[bool, str | None, str]]] | None
        ) = None,
        is_turn_active: Callable[[], bool] | None = None,
        in_subview: bool = False,
    ) -> None:
        self._model = model
        self._in_subview = in_subview
        self._active_tab: SkillTabKey = initial_tab if initial_tab in _TAB_SEQUENCE else "installed"
        self._nav = FilterListNav(
            query=initial_query,
            focus="filter" if initial_query else "list",
            page_step=_LIST_PAGE_STEP,
        )
        self._auto_check_updates = auto_check_updates

        self._fetch_catalog_fn = fetch_catalog_fn
        self._install_skill_fn = install_skill_fn
        self._remove_skill_fn = remove_skill_fn
        self._check_updates_fn = check_updates_fn
        self._apply_update_fn = apply_update_fn
        self._set_registry_fn = set_registry_fn
        self._reload_fn = reload_fn
        self._copy_fn = copy_fn
        self._stage_skill_fn = stage_skill_fn
        self._fetch_mcp_skill_fn = fetch_mcp_skill_fn
        self._is_turn_active = is_turn_active
        self._fetched_mcp_markdown: dict[tuple[str, str], str] = {}

        self._view: Literal["split", "reader"] = "split"
        self._show_detail = True
        self._reader_entry: InstalledSkillEntry | None = None
        self._reader_scroll = 0
        self._reader_width: int | None = None

        self._folded_groups: set[str] = set()
        self._confirm_remove: str | None = None
        self._confirm_remove_entry: InstalledSkillEntry | None = None

        self._custom_input_active = False
        self._custom_buf = ""
        self._custom_caret = 0

        self._loading_catalog = False
        self._status = ""
        self._status_kind: Literal["info", "warning", "error"] = "info"

        self._nav.cursor = self._first_leaf_index(self._build_nodes())

    @property
    def model(self) -> SkillCapabilityModel:
        return self._model

    @property
    def active_tab(self) -> SkillTabKey:
        return self._active_tab

    @property
    def focus(self) -> Literal["filter", "list"]:
        return self._focus

    @property
    def view(self) -> Literal["split", "reader"]:
        return self._view

    @property
    def in_custom_registry_input(self) -> bool:
        return self._custom_input_active

    def set_viewport(self, cols: int, rows: int) -> None:
        self._reader_width = max(1, cols - 3) if compact_viewport(cols, rows) else None

    def _turn_active(self) -> bool:
        return bool(self._is_turn_active()) if self._is_turn_active is not None else False

    def _is_active_registry_mcp(self) -> bool:
        url = self._model.active_registry_url.strip().lower()
        if url.startswith("mcp:") or url.startswith(MCP_REGISTRY_PREFIX):
            return True
        return any(r.active and r.kind == "mcp" for r in self._model.registries)

    def _is_mcp_catalog_entry(self, entry: CatalogSkillEntry) -> bool:
        if self._is_active_registry_mcp():
            return True
        label = entry.source_label.strip().lower()
        return label.startswith("mcp:") or label.startswith(MCP_REGISTRY_PREFIX)

    def _guard_mutation(self) -> bool:
        if self._turn_active():
            self._status = "wait for active turn to finish before modifying skills"
            self._status_kind = "warning"
            return True
        return False

    def initial_effect(self) -> Callable[[], Awaitable[None]] | None:
        """Optional startup async effect when opening directly onto ``available`` or update check."""
        need_catalog = (
            self._active_tab == "available"
            and not self._model.catalog_loaded
            and self._fetch_catalog_fn is not None
        )
        need_updates = (
            self._auto_check_updates
            and not self._model.updates_checked
            and self._check_updates_fn is not None
        )
        if not need_catalog and not need_updates:
            return None

        if need_catalog:
            self._loading_catalog = True
            self._status = "loading skill catalog…"
            self._status_kind = "info"
        elif need_updates:
            self._status = "checking skill updates…"
            self._status_kind = "info"

        async def _startup() -> None:
            if need_catalog and self._fetch_catalog_fn is not None:
                try:
                    self._model = await self._fetch_catalog_fn()
                    self._cursor = self._first_leaf_index(self._build_nodes())
                    if self._model.catalog_error:
                        self._status = self._model.catalog_error
                        self._status_kind = "error"
                    else:
                        self._status = f"loaded {self._model.catalog_count} available skills"
                        self._status_kind = "info"
                finally:
                    self._loading_catalog = False
            if need_updates and self._check_updates_fn is not None:
                ok, next_model, msg = await self._check_updates_fn()
                if next_model is not None:
                    self._model = next_model
                self._status = msg or ("updates checked" if ok else "update check failed")
                self._status_kind = "info" if ok else "error"

        return _startup

    def on_effect_error(self, exc: Exception) -> None:
        self._loading_catalog = False
        self._status = sanitize_display_text(f"action failed: {exc}", preserve_newlines=False)
        self._status_kind = "error"

    @staticmethod
    def _first_leaf_index(nodes: Sequence[_SkillRowNode]) -> int:
        for idx, node in enumerate(nodes):
            if not node.is_group:
                return idx
        return 0

    def _clamped_cursor(self, nodes: Sequence[_SkillRowNode]) -> int:
        if not nodes:
            return 0
        return max(0, min(self._cursor, len(nodes) - 1))

    def _current_node(self, nodes: Sequence[_SkillRowNode] | None = None) -> _SkillRowNode | None:
        resolved = self._build_nodes() if nodes is None else nodes
        if not resolved:
            return None
        return resolved[self._clamped_cursor(resolved)]

    def _build_nodes(self) -> list[_SkillRowNode]:
        q = self._query.strip()
        if self._active_tab == "installed":
            return self._build_installed_nodes(q)
        if self._active_tab == "available":
            return self._build_available_nodes(q)
        return self._build_registry_nodes(q)

    def _build_installed_nodes(self, query: str) -> list[_SkillRowNode]:
        nodes: list[_SkillRowNode] = []
        for grp in self._model.installed_groups:
            matched = [e for e in grp.entries if not query or e.matches(query)]
            keep_empty_managed = (
                not matched
                and grp.kind == "managed"
                and (not query or query.casefold() in grp.key.casefold())
            )
            if not matched and not keep_empty_managed:
                continue
            grp_id = f"installed:{grp.kind}:{grp.key}"
            nodes.append(
                _SkillRowNode(
                    row_id=f"group:{grp_id}",
                    group_id=grp_id,
                    is_group=True,
                    installed_group=grp,
                    child_count=len(matched),
                )
            )
            if grp_id not in self._folded_groups:
                for entry in matched:
                    nodes.append(
                        _SkillRowNode(
                            row_id=f"skill:{grp_id}:{entry.remote_uri or entry.manifest_path}",
                            group_id=grp_id,
                            is_group=False,
                            installed_group=grp,
                            installed_entry=entry,
                        )
                    )
        return nodes

    def _build_available_nodes(self, query: str) -> list[_SkillRowNode]:
        if not self._model.catalog_loaded:
            return []
        nodes: list[_SkillRowNode] = []
        for grp in self._model.catalog_groups:
            matched = [e for e in grp.entries if not query or e.matches(query)]
            if not matched:
                continue
            grp_id = f"available:{grp.key}"
            source = self._model.active_registry_url
            nodes.append(
                _SkillRowNode(
                    row_id=f"group:{source}:{grp_id}",
                    group_id=grp_id,
                    is_group=True,
                    catalog_group=grp,
                    child_count=len(matched),
                )
            )
            if grp_id not in self._folded_groups:
                for entry in matched:
                    nodes.append(
                        _SkillRowNode(
                            row_id=f"catalog:{source}:{grp.key}:{entry.repo_subdir}:{entry.name}",
                            group_id=grp_id,
                            is_group=False,
                            catalog_group=grp,
                            catalog_entry=entry,
                        )
                    )
        return nodes

    def _build_registry_nodes(self, query: str) -> list[_SkillRowNode]:
        marketplace_regs = [
            r
            for r in self._model.registries
            if r.kind in ("marketplace", "custom") and (not query or r.matches(query))
        ]
        mcp_regs = [
            r for r in self._model.registries if r.kind == "mcp" and (not query or r.matches(query))
        ]
        nodes: list[_SkillRowNode] = []
        for title, items in (("Marketplace", marketplace_regs), ("MCP Servers", mcp_regs)):
            if not items:
                continue
            grp_id = f"registries:{title}"
            nodes.append(
                _SkillRowNode(
                    row_id=f"group:{grp_id}",
                    group_id=grp_id,
                    is_group=True,
                    registry_group_title=title,
                    child_count=len(items),
                )
            )
            if grp_id not in self._folded_groups:
                for reg in items:
                    nodes.append(
                        _SkillRowNode(
                            row_id=f"registry:{reg.key}",
                            group_id=grp_id,
                            is_group=False,
                            registry_group_title=title,
                            registry_entry=reg,
                        )
                    )
        return nodes

    def _node_to_sheet_row(self, node: _SkillRowNode, glyphs: GlyphSet) -> SheetRow:
        if node.is_group:
            is_folded = node.group_id in self._folded_groups
            noun = "skill" if node.child_count == 1 else "skills"
            if node.installed_group is not None:
                grp = node.installed_group
                if grp.kind == "managed":
                    meta = f"managed · {node.child_count} {noun}"
                elif grp.kind == "override":
                    meta = f"agent override · {node.child_count} {noun}"
                elif grp.kind == "mcp_registry":
                    meta = f"live MCP · {node.child_count} {noun}"
                else:
                    meta = f"{node.child_count} {noun}"
                return SheetRow(
                    key=node.row_id,
                    label=grp.key,
                    meta=meta,
                    depth=0,
                    folded=is_folded,
                )
            if node.catalog_group is not None:
                cgrp = node.catalog_group
                meta = f"{node.child_count} {noun}"
                if cgrp.description:
                    meta = f"{meta} · {cgrp.description}"
                return SheetRow(
                    key=node.row_id,
                    label=cgrp.key,
                    meta=meta,
                    depth=0,
                    folded=is_folded,
                )
            reg_noun = "source" if node.child_count == 1 else "sources"
            return SheetRow(
                key=node.row_id,
                label=node.registry_group_title or "Registries",
                meta=f"{node.child_count} {reg_noun}",
                depth=0,
                folded=is_folded,
            )

        if node.installed_entry is not None:
            ent = node.installed_entry
            dim = False
            if ent.update_status == "update_available":
                badge = f"{glyphs.needs_you} update"
                badge_slot = "state.attention"
            elif ent.update_status in _DIRTY_STATUSES:
                badge = "dirty"
                badge_slot = "state.warn_dim"
            elif not ent.active_for_agent:
                badge = ent.inactive_label
                badge_slot = "muted"
                dim = True
            elif ent.is_live_mcp:
                badge = "live mcp"
                badge_slot = "role.peer"
            elif ent.source_origin == "mcp":
                badge = "mcp"
                badge_slot = "role.peer"
            elif ent.provenance_status == "managed":
                badge = "managed"
                badge_slot = "muted"
            else:
                badge = "local"
                badge_slot = "muted"

            return SheetRow(
                key=node.row_id,
                label=ent.name,
                badge=badge,
                badge_slot=badge_slot,
                depth=1,
                folded=None,
                dim=dim,
                trail=_installed_trail(ent),
                trail_slot="muted",
            )

        if node.catalog_entry is not None:
            cent = node.catalog_entry
            badge = "installed" if cent.installed else ""
            badge_slot = "state.ok_tick" if cent.installed else "muted"
            trail = cent.repo_subdir if cent.repo_subdir and cent.repo_subdir != "." else ""
            return SheetRow(
                key=node.row_id,
                label=cent.name,
                badge=badge,
                badge_slot=badge_slot,
                depth=1,
                folded=None,
                dim=cent.installed,
                trail=trail,
                trail_slot="muted",
            )

        assert node.registry_entry is not None
        rent = node.registry_entry
        st_glyph = glyphs.done_dot if rent.active else glyphs.idle
        st_slot = "state.ok_tick" if rent.active else "muted"
        if rent.kind == "mcp":
            badge = "mcp"
            badge_slot = "role.peer"
        else:
            badge = ""
            badge_slot = "muted"
        short_reg_label = rent.display_name.removeprefix("https://").removeprefix("http://")
        trail = (
            f"{rent.skill_count} {'skill' if rent.skill_count == 1 else 'skills'}"
            if rent.skill_count is not None
            else ""
        )
        return SheetRow(
            key=node.row_id,
            label=short_reg_label,
            badge=badge,
            badge_slot=badge_slot,
            depth=1,
            folded=None,
            state_glyph=st_glyph,
            state_slot=st_slot,
            trail=trail,
            trail_slot="muted",
        )

    def _build_split_detail(
        self, node: _SkillRowNode | None, glyphs: GlyphSet
    ) -> SheetDetail | None:
        if not self._show_detail:
            return None
        muted_s = resolve_style("muted")
        text_s = resolve_style("text")
        edge_s = resolve_style("code.edge")
        rule_ch = glyphs.turn_rule[0] if glyphs.turn_rule else "─"

        if node is None:
            if self._active_tab == "available":
                msg = (
                    "Fetching available skills from active registry…"
                    if self._loading_catalog
                    else (
                        f"Error: {self._model.catalog_error}"
                        if self._model.catalog_error
                        else "Press ctrl+r or enter to fetch skills from the active registry."
                    )
                )
                slot = "state.fail" if self._model.catalog_error else "muted"
                lines = [
                    _kv_line("registry", self._model.active_registry_display),
                    _kv_line("install", self._model.managed_directory_display),
                    Text(""),
                    *_wrap_description_lines(msg, slot=slot),
                ]
                return SheetDetail(
                    lines=tuple(lines),
                    title="available skills",
                    meta=self._model.active_registry_display,
                    scroll=self._detail_scroll,
                )
            return None

        if node.installed_entry is not None:
            ent = node.installed_entry
            if ent.is_live_mcp:
                if not ent.active_for_agent:
                    state_word = "disabled"
                elif ent.mcp_skill_active:
                    state_word = "active"
                else:
                    state_word = "live"
                meta = f"{ent.group_key} · mcp · {state_word}"
            else:
                state_word = "active" if ent.active_for_agent else "shadowed"
                meta = f"{ent.group_key} · {ent.provenance_status} · {state_word}"
            lines: list[Text] = []
            if ent.description:
                lines.extend(_wrap_description_lines(ent.description))
                lines.append(Text(""))
            if ent.is_live_mcp:
                lines.append(_kv_line("uri", ent.remote_uri or str(ent.manifest_path)))
            else:
                lines.append(_kv_line("location", str(ent.manifest_path)))
            lines.append(_kv_line("source", ent.provenance_summary or ent.provenance_status))
            if ent.installed_detail:
                lines.append(_kv_line("installed", ent.installed_detail))
            if ent.resource_dirs:
                lines.append(_kv_line("resources", " · ".join(ent.resource_dirs)))
            if not ent.active_for_agent:
                shadow_reason = (
                    "disabled by MCP skill policy for this agent or server"
                    if ent.is_live_mcp
                    else (
                        "shadowed by per-agent config.skills override"
                        if self._model.has_agent_override
                        else "shadowed by later duplicate skill"
                    )
                )
                lines.append(_kv_line("status", shadow_reason, value_slot="state.warn_dim"))
            if ent.update_status:
                lines.extend(self._format_update_callout(ent, glyphs))
            if self._model.remote_env_warning and not ent.is_live_mcp:
                lines.append(Text(""))
                lines.extend(
                    _wrap_description_lines(self._model.remote_env_warning, slot="state.warn_dim")
                )

            lines.append(Text(""))
            rule = Text()
            rule.append(f"{rule_ch * 2} SKILL.md ", style=muted_s)
            rule.append(rule_ch * 28, style=edge_s)
            lines.append(rule)
            body_text = self._live_mcp_body(ent) if ent.is_live_mcp else ent.body_preview
            if ent.is_live_mcp and body_text is None:
                hint_msg = (
                    "Not fetched yet — press v to fetch and read SKILL.md."
                    if self._fetch_mcp_skill_fn is not None
                    else "Loaded lazily on demand via read_mcp_skill (not prefetched)."
                )
                lines.append(Text(hint_msg, style=muted_s))
            elif body_text:
                for body_line in body_text.splitlines():
                    lines.append(Text(body_line, style=text_s))
            else:
                lines.append(Text("(empty SKILL.md body)", style=muted_s))

            return SheetDetail(
                lines=tuple(lines),
                title=ent.name,
                meta=meta,
                scroll=self._detail_scroll,
            )

        if node.installed_group is not None:
            grp = node.installed_group
            lines = []
            if grp.kind == "mcp_registry":
                lines.append(_kv_line("scope", "live MCP server"))
                lines.append(_kv_line("skills", str(len(grp.entries))))
                lines.append(Text(""))
                lines.extend(
                    _wrap_description_lines(
                        "Enabled skills are available via read_mcp_skill without a local install.",
                        slot="muted",
                    )
                )
            else:
                if grp.directory is not None:
                    lines.append(_kv_line("directory", str(grp.directory)))
                else:
                    lines.append(_kv_line("scope", "explicit per-agent config.skills"))
                lines.append(_kv_line("skills", str(len(grp.entries))))
            if not grp.exists:
                lines.append(Text(""))
                lines.append(
                    Text(
                        "Directory does not exist yet; installing a skill will create it.",
                        style=muted_s,
                    )
                )
            elif not grp.entries:
                lines.append(Text(""))
                lines.append(
                    Text(
                        "No skills installed here yet · press → for available skills.",
                        style=muted_s,
                    )
                )
            return SheetDetail(
                lines=tuple(lines),
                title=grp.key,
                meta=grp.kind,
                scroll=self._detail_scroll,
            )

        if node.catalog_entry is not None:
            cent = node.catalog_entry
            is_mcp = self._is_mcp_catalog_entry(cent)
            meta = f"{cent.source_label} · {'installed' if cent.installed else 'available'}"
            lines = []
            if cent.description:
                lines.extend(_wrap_description_lines(cent.description))
            else:
                lines.append(Text("No description provided.", style=muted_s))
            lines.append(Text(""))
            lines.append(_kv_line("source", cent.source_label))
            if cent.repo_subdir:
                lines.append(_kv_line("path", cent.repo_subdir))
            if cent.bundle_name:
                bundle_txt = (
                    f"{cent.bundle_name} — {cent.bundle_description}"
                    if cent.bundle_description
                    else cent.bundle_name
                )
                lines.append(_kv_line("bundle", bundle_txt))
            lines.append(Text(""))
            if is_mcp:
                lines.extend(
                    _wrap_description_lines(
                        "advanced · local copy (not recommended — MCP skills are usable live without installing)",
                        slot="state.warn_dim",
                    )
                )
            if cent.installed:
                lines.extend(
                    _wrap_description_lines(
                        f"{glyphs.done_dot} Installed in {self._model.managed_directory_display}",
                        slot="state.ok_dim",
                    )
                )
            else:
                install_hint = (
                    f"enter / i to install local copy into {self._model.managed_directory_display} (advanced)"
                    if is_mcp
                    else f"enter / i to install into {self._model.managed_directory_display}"
                )
                lines.extend(_wrap_description_lines(install_hint, slot="muted"))
            return SheetDetail(
                lines=tuple(lines),
                title=cent.name,
                meta=meta,
                scroll=self._detail_scroll,
            )

        if node.catalog_group is not None:
            cgrp = node.catalog_group
            lines = []
            if cgrp.description:
                lines.extend(_wrap_description_lines(cgrp.description))
                lines.append(Text(""))
            lines.append(_kv_line("skills", str(len(cgrp.entries))))
            lines.append(_kv_line("registry", self._model.active_registry_display))
            return SheetDetail(
                lines=tuple(lines),
                title=cgrp.key,
                meta="bundle",
                scroll=self._detail_scroll,
            )

        if node.registry_entry is not None:
            rent = node.registry_entry
            meta = (
                "active" if rent.active else ("mcp server" if rent.kind == "mcp" else "configured")
            )
            lines = [_kv_line("selector", rent.key), _kv_line("kind", rent.kind)]
            if rent.skill_count is not None:
                lines.append(_kv_line("skills", str(rent.skill_count)))
            if rent.description:
                lines.append(Text(""))
                lines.extend(_wrap_description_lines(rent.description, slot="muted"))
            if rent.kind == "mcp":
                lines.append(Text(""))
                lines.extend(
                    _wrap_description_lines(
                        "advanced · local copy (not recommended — MCP skills are usable live without installing)",
                        slot="state.warn_dim",
                    )
                )
            lines.append(Text(""))
            lines.append(
                Text("enter to set active registry · n to add custom URL/repo/path", style=muted_s)
            )
            return SheetDetail(
                lines=tuple(lines),
                title=rent.display_name,
                meta=meta,
                scroll=self._detail_scroll,
            )

        return SheetDetail(
            lines=(Text(f"{node.child_count} skill sources", style=text_s),),
            title=node.registry_group_title or "Registries",
            meta="registries",
            scroll=self._detail_scroll,
        )

    def _format_update_callout(self, entry: InstalledSkillEntry, glyphs: GlyphSet) -> list[Text]:
        status_key = entry.update_status or ""
        label = COMMON_UPDATE_STATUS_LABELS.get(cast("Any", status_key), status_key)
        lines: list[Text] = []
        if status_key == "update_available":
            rev_note = f" → @{entry.available_revision}" if entry.available_revision else ""
            detail_note = f" ({entry.update_detail})" if entry.update_detail else ""
            lines.append(
                _kv_line(
                    "update",
                    f"{glyphs.needs_you} {label}{rev_note}{detail_note} · press u to apply",
                    value_slot="state.attention",
                )
            )
        elif status_key in _DIRTY_STATUSES:
            lines.append(
                _kv_line(
                    "update",
                    f"{glyphs.needs_you} local modifications · press F to force overwrite",
                    value_slot="state.attention",
                )
            )
        elif status_key in ("up_to_date", "updated"):
            lines.append(_kv_line("update", label, value_slot="state.ok_dim"))
        else:
            extra = f" ({entry.update_detail})" if entry.update_detail else ""
            lines.append(_kv_line("update", f"{label}{extra}", value_slot="muted"))
        return lines

    def _build_reader_lines(self, entry: InstalledSkillEntry, glyphs: GlyphSet) -> list[Text]:
        muted_s = resolve_style("muted")
        text_s = resolve_style("text")
        edge_s = resolve_style("code.edge")
        rule_ch = glyphs.turn_rule[0] if glyphs.turn_rule else "─"

        lines: list[Text] = []
        if entry.description:
            lines.extend(_wrap_description_lines(entry.description, width=88))
            lines.append(Text(""))
        if entry.is_live_mcp:
            lines.append(_kv_line("uri", entry.remote_uri or str(entry.manifest_path)))
        else:
            lines.append(_kv_line("location", str(entry.manifest_path)))
        lines.append(_kv_line("source", entry.provenance_summary or entry.provenance_status))
        if entry.resource_dirs:
            lines.append(_kv_line("resources", " · ".join(entry.resource_dirs)))
        lines.append(Text(""))
        lines.append(Text(rule_ch * min(48, self._reader_width or 48), style=edge_s))

        if entry.is_live_mcp:
            cached_body = self._live_mcp_body(entry)
            if cached_body is None:
                lines.append(
                    Text(
                        "Not fetched yet — press v from the list to fetch SKILL.md.",
                        style=muted_s,
                    )
                )
            elif not cached_body.strip():
                lines.append(Text("(empty SKILL.md body)", style=muted_s))
            else:
                cleaned = sanitize_display_text(cached_body, preserve_newlines=True)
                for ln in cleaned.splitlines():
                    lines.append(Text(ln.rstrip(), style=text_s))
        else:
            md_lines = _read_full_skill_markdown(entry)
            if not md_lines:
                lines.append(Text("(empty SKILL.md body)", style=muted_s))
            else:
                for ln in md_lines:
                    lines.append(Text(ln, style=text_s))
        if self._reader_width is not None:
            return [part for line in lines for part in _wrap_cell_text(line, self._reader_width)]
        return lines

    def _build_summary(self, glyphs: GlyphSet) -> str:
        parts: list[str] = [f"{self._model.active_count} active"]
        parts.append(f"managed {self._model.managed_directory_display}")
        if self._model.updatable_count > 0:
            parts.append(f"{glyphs.needs_you} {self._model.updatable_count} updatable")
        if self._active_tab in ("available", "registries"):
            short_active = self._model.active_registry_display.removeprefix(
                "https://"
            ).removeprefix("http://")
            parts.append(short_active)
        return " · ".join(parts)

    def _build_hints(self, cur: _SkillRowNode | None) -> tuple[SheetHint, ...]:
        if self._confirm_remove is not None:
            return (enter_hint("confirm remove"), esc_hint("cancel"))
        if self._custom_input_active:
            return (
                enter_hint("set registry"),
                action_hint("ctrl+u", "clear"),
                esc_hint("cancel"),
            )

        enter_verb: str | None = None
        actions: list[SheetHint] = []
        on_group = cur is not None and cur.is_group
        if on_group:
            enter_verb = "fold"
        elif (
            self._active_tab == "installed" and cur is not None and cur.installed_entry is not None
        ):
            ent = cur.installed_entry
            enter_verb = (
                "fetch & read"
                if ent.is_live_mcp
                and self._live_mcp_body(ent) is None
                and self._fetch_mcp_skill_fn is not None
                else "read"
            )
            if not self._model.updates_checked:
                actions.append(action_hint("u", "check updates"))
            elif ent.update_status == "update_available":
                actions.append(action_hint("u", "update"))
            elif ent.update_status in _DIRTY_STATUSES:
                actions.append(action_hint("F", "force update"))
            if self._model.updatable_count > 1:
                actions.append(action_hint("U", "update all"))
            if ent.is_managed_dir:
                actions.append(action_hint("x", "remove"))
            actions.append(action_hint("s", "stage"))
        elif self._active_tab == "available":
            if not self._model.catalog_loaded:
                if self._fetch_catalog_fn is not None:
                    enter_verb = "load"
            elif (
                cur is not None
                and cur.catalog_entry is not None
                and not cur.catalog_entry.installed
            ):
                enter_verb = (
                    "install local copy (advanced)"
                    if self._is_mcp_catalog_entry(cur.catalog_entry)
                    else "install"
                )
        elif self._active_tab == "registries":
            if cur is not None and cur.registry_entry is not None:
                enter_verb = "activate"
            actions.append(action_hint("n", "custom URL"))

        return list_hints(
            enter=enter_verb,
            actions=actions,
            detail=True,
            show_scroll=self._show_detail,
            has_query=bool(self._query),
            in_subview=self._in_subview,
        )

    def _tabs(self) -> tuple[SheetTab, ...]:
        return (
            SheetTab(label="installed", key="installed", badge=str(self._model.installed_count)),
            SheetTab(
                label="available",
                key="available",
                badge=str(self._model.catalog_count) if self._model.catalog_loaded else "",
            ),
            SheetTab(label="registries", key="registries", badge=str(len(self._model.registries))),
        )

    def _empty_list_message(self) -> str:
        if self._query.strip():
            return "no matching skills"
        if self._active_tab == "available":
            if self._loading_catalog:
                return "loading skill catalog…"
            if self._model.catalog_error:
                return f"catalog unavailable: {self._model.catalog_error}"
            if not self._model.catalog_loaded:
                return "press enter or ctrl+r to load available skills"
            return "no skills found in active registry"
        if self._active_tab == "registries":
            return "no skill registries configured — press n to add one"
        return "no skills installed"

    def frame(self) -> SheetFrame:
        g = resolve_glyph_set()

        if self._view == "reader" and self._reader_entry is not None:
            entry = self._reader_entry
            reader_lines = self._build_reader_lines(entry, g)
            clamped = max(0, min(max(0, len(reader_lines) - 1), self._reader_scroll))
            self._reader_scroll = clamped
            return SheetFrame(
                title=f"skills · {entry.name} · SKILL.md",
                summary=f"{entry.group_key} · {len(reader_lines)} lines",
                rows=(),
                cursor=-1,
                detail=SheetDetail(
                    lines=tuple(reader_lines),
                    title="",
                    meta="",
                    scroll=clamped,
                    keep_at_narrow=True,
                ),
                tall=True,
                fill_height=True,
                status=self._status,
                status_kind=self._status_kind,
                hints=(
                    scroll_hint(full_pane=True, priority=PRIO_NAV),
                    action_hint("ctrl+y", "copy path"),
                    esc_hint("back"),
                ),
                empty_message="",
            )

        nodes = self._build_nodes()
        cursor = self._clamped_cursor(nodes)
        self._cursor = cursor
        cur = nodes[cursor] if nodes else None

        tabs = () if self._custom_input_active else self._tabs()
        active_idx = _TAB_SEQUENCE.index(self._active_tab)
        detail = self._build_split_detail(cur, g)

        title = "skills · registry" if self._custom_input_active else "skills"
        input_val = (self._custom_buf, self._custom_caret) if self._custom_input_active else None
        query_val = None if self._custom_input_active else self._query

        return SheetFrame(
            title=title,
            summary=self._build_summary(g),
            rows=tuple(self._node_to_sheet_row(n, g) for n in nodes),
            cursor=cursor,
            query=query_val,
            query_placeholder=f"type to filter {self._active_tab}…",
            input_value=input_val,
            input_placeholder=(
                "https://github.com/owner/repo, local path, or mcp:<server>…"
                if self._custom_input_active
                else ""
            ),
            status=self._status,
            status_kind=self._status_kind,
            hints=self._build_hints(cur),
            empty_message=self._empty_list_message(),
            tabs=tabs,
            active_tab=active_idx,
            detail=detail,
            tall=True,
            fill_height=True,
        )

    # ------------------------------------------------------------------
    # Async effects & actions
    # ------------------------------------------------------------------

    def _trigger_fetch_catalog(self) -> SheetStep[SkillSheetResult | None]:
        if self._fetch_catalog_fn is None:
            self._status = "catalog fetch unavailable"
            self._status_kind = "warning"
            return SheetStep()
        fn = self._fetch_catalog_fn
        self._loading_catalog = True
        self._status = "loading skill catalog…"
        self._status_kind = "info"

        async def _load() -> None:
            try:
                self._model = await fn()
                self._cursor = self._first_leaf_index(self._build_nodes())
                if self._model.catalog_error:
                    self._status = self._model.catalog_error
                    self._status_kind = "error"
                else:
                    self._status = f"loaded {self._model.catalog_count} available skills"
                    self._status_kind = "info"
            finally:
                self._loading_catalog = False

        return SheetStep(effect=_load)

    def _trigger_install(self, entry: CatalogSkillEntry) -> SheetStep[SkillSheetResult | None]:
        if entry.installed:
            self._status = f"{entry.name} is already installed"
            self._status_kind = "info"
            return SheetStep()
        if self._guard_mutation():
            return SheetStep()
        if self._install_skill_fn is None:
            self._status = f"install unavailable for {entry.name}"
            self._status_kind = "warning"
            return SheetStep()

        fn = self._install_skill_fn
        self._status = f"installing {entry.name}…"
        self._status_kind = "info"

        is_mcp = self._is_mcp_catalog_entry(entry)

        async def _install() -> None:
            ok, next_model, msg = await fn(entry)
            if next_model is not None:
                self._model = next_model
            default_ok = (
                f"installed local copy of {entry.name} (advanced — MCP skills are usable live)"
                if is_mcp
                else f"installed {entry.name}"
            )
            self._status = msg or (default_ok if ok else f"failed to install {entry.name}")
            self._status_kind = "info" if ok else "error"

        return SheetStep(effect=_install)

    def _arm_remove(self, entry: InstalledSkillEntry) -> SheetStep[SkillSheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        if entry.is_live_mcp:
            self._status = "live MCP skill — disconnect the MCP server to remove"
            self._status_kind = "info"
            return SheetStep()
        if not entry.is_managed_dir:
            self._status = (
                "unmanaged/external directory — only skills in "
                f"{self._model.managed_directory_display} can be removed"
            )
            self._status_kind = "warning"
            return SheetStep()
        if self._remove_skill_fn is None:
            self._status = f"remove unavailable for {entry.name}"
            self._status_kind = "warning"
            return SheetStep()
        self._confirm_remove = entry.name
        self._confirm_remove_entry = entry
        self._status = f"remove '{entry.name}'? press enter/y to confirm · esc to cancel"
        self._status_kind = "warning"
        return SheetStep()

    def _trigger_remove(self, entry: InstalledSkillEntry) -> SheetStep[SkillSheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        if self._remove_skill_fn is None:
            return SheetStep()
        fn = self._remove_skill_fn
        self._status = f"removing {entry.name}…"
        self._status_kind = "info"

        async def _remove() -> None:
            ok, next_model, msg = await fn(entry)
            if next_model is not None:
                self._model = next_model
            nodes = self._build_nodes()
            self._cursor = self._clamped_cursor(nodes)
            self._status = msg or (
                f"removed {entry.name}" if ok else f"failed to remove {entry.name}"
            )
            self._status_kind = "info" if ok else "error"

        return SheetStep(effect=_remove)

    def _trigger_check_updates(self) -> SheetStep[SkillSheetResult | None]:
        if self._check_updates_fn is None:
            self._status = "update check unavailable"
            self._status_kind = "warning"
            return SheetStep()
        fn = self._check_updates_fn
        self._status = "checking skill updates…"
        self._status_kind = "info"

        async def _check() -> None:
            ok, next_model, msg = await fn()
            if next_model is not None:
                self._model = next_model
            self._status = msg or ("updates checked" if ok else "update check failed")
            self._status_kind = "info" if ok else "error"

        return SheetStep(effect=_check)

    def _trigger_apply_update(
        self,
        entry: InstalledSkillEntry | None,
        *,
        force: bool,
    ) -> SheetStep[SkillSheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        if self._apply_update_fn is None:
            self._status = "skill update unavailable"
            self._status_kind = "warning"
            return SheetStep()
        fn = self._apply_update_fn
        target_label = entry.name if entry is not None else f"{self._model.updatable_count} skills"
        verb = "force-updating" if force else "updating"
        self._status = f"{verb} {target_label}…"
        self._status_kind = "info"

        async def _apply() -> None:
            ok, next_model, msg = await fn(entry, force)
            if next_model is not None:
                self._model = next_model
            self._status = msg or (
                f"updated {target_label}" if ok else f"failed to update {target_label}"
            )
            self._status_kind = "info" if ok else "error"

        return SheetStep(effect=_apply)

    def _trigger_set_registry(
        self,
        selector: str,
        *,
        from_custom_input: bool = False,
    ) -> SheetStep[SkillSheetResult | None]:
        if self._guard_mutation():
            return SheetStep()
        if self._set_registry_fn is None:
            self._status = "registry switching unavailable"
            self._status_kind = "warning"
            return SheetStep()
        normalized = _normalize_registry_input(selector)
        if not normalized:
            self._status = "enter a registry URL, local path, or mcp:<server>"
            self._status_kind = "warning"
            return SheetStep()

        fn = self._set_registry_fn
        self._status = f"switching registry to {normalized}…"
        self._status_kind = "info"

        async def _switch() -> None:
            ok, next_model, msg = await fn(normalized)
            if next_model is not None:
                self._model = next_model
                self._cursor = self._first_leaf_index(self._build_nodes())
            if ok and from_custom_input:
                self._custom_input_active = False
                self._custom_buf = ""
                self._custom_caret = 0
            self._status = msg or (
                f"active registry set to {self._model.active_registry_display}"
                if ok
                else "failed to switch registry"
            )
            self._status_kind = "info" if ok else "error"

        return SheetStep(effect=_switch)

    def _trigger_reload(self) -> SheetStep[SkillSheetResult | None]:
        if self._active_tab == "available" and self._fetch_catalog_fn is not None:
            return self._trigger_fetch_catalog()
        if self._active_tab == "installed":
            if self._reload_fn is not None:
                if self._guard_mutation():
                    return SheetStep()
                fn = self._reload_fn
                self._status = "reloading skills…"
                self._status_kind = "info"

                async def _reload() -> None:
                    self._model = await fn()
                    self._cursor = self._clamped_cursor(self._build_nodes())
                    self._status = "skills reloaded"
                    self._status_kind = "info"

                return SheetStep(effect=_reload)
            if self._check_updates_fn is not None:
                return self._trigger_check_updates()
        if self._reload_fn is not None:
            if self._guard_mutation():
                return SheetStep()
            fn = self._reload_fn
            self._status = "reloading skills…"
            self._status_kind = "info"

            async def _reload_any() -> None:
                self._model = await fn()
                self._status = "skills reloaded"
                self._status_kind = "info"

            return SheetStep(effect=_reload_any)
        if self._fetch_catalog_fn is not None:
            return self._trigger_fetch_catalog()
        return SheetStep()

    def _copy_current(self, cur: _SkillRowNode | None) -> SheetStep[SkillSheetResult | None]:
        text = ""
        label = "skill info"
        if self._view == "reader" and self._reader_entry is not None:
            if self._reader_entry.is_live_mcp and self._reader_entry.remote_uri:
                text = self._reader_entry.remote_uri
                label = f"{self._reader_entry.name} URI"
            else:
                text = str(self._reader_entry.manifest_path)
                label = f"{self._reader_entry.name} path"
        elif cur is not None:
            if cur.installed_entry is not None:
                if cur.installed_entry.is_live_mcp and cur.installed_entry.remote_uri:
                    text = cur.installed_entry.remote_uri
                    label = f"{cur.installed_entry.name} URI"
                else:
                    text = str(cur.installed_entry.manifest_path)
                    label = f"{cur.installed_entry.name} path"
            elif cur.installed_group is not None and cur.installed_group.directory is not None:
                text = str(cur.installed_group.directory)
                label = f"{cur.installed_group.key} directory"
            elif cur.catalog_entry is not None:
                cent = cur.catalog_entry
                raw_url = getattr(cent.catalog_item, "source_url", None) or cent.source_label
                text = (
                    f"{raw_url} ({cent.repo_subdir})"
                    if cent.repo_subdir and cent.repo_subdir != "."
                    else str(raw_url)
                )
                label = f"{cent.name} source"
            elif cur.registry_entry is not None:
                text = cur.registry_entry.key
                label = "registry URL"

        if not text:
            self._status = "nothing to copy on current row"
            self._status_kind = "info"
            return SheetStep()

        if self._copy_fn is not None:
            ok, msg = self._copy_fn(text, label)
        else:
            ok, msg = copy_text_with_fallback_file(text, label=label)
        self._status = msg
        self._status_kind = "info" if ok or msg.startswith("saved to ") else "error"
        return SheetStep()

    def _live_mcp_body(self, entry: InstalledSkillEntry) -> str | None:
        if not entry.is_live_mcp:
            return entry.body_preview
        key = (entry.mcp_server or "", entry.remote_uri or "")
        if key in self._fetched_mcp_markdown:
            return self._fetched_mcp_markdown[key]
        if entry.mcp_skill_loaded or entry.body_preview:
            return entry.body_preview
        return None

    def _open_reader(self, entry: InstalledSkillEntry) -> SheetStep[SkillSheetResult | None]:
        if entry.is_live_mcp and self._live_mcp_body(entry) is None:
            if self._fetch_mcp_skill_fn is not None:
                fn = self._fetch_mcp_skill_fn
                key = (entry.mcp_server or "", entry.remote_uri or "")
                self._status = f"fetching {entry.name} SKILL.md…"
                self._status_kind = "info"

                async def _fetch() -> None:
                    ok, body, msg = await fn(entry)
                    if ok and body is not None:
                        self._fetched_mcp_markdown[key] = body
                        self._reader_entry = entry
                        self._reader_scroll = 0
                        self._view = "reader"
                        self._status = msg or f"loaded {entry.name} SKILL.md"
                        self._status_kind = "info"
                    else:
                        self._status = msg or f"failed to fetch {entry.name} SKILL.md"
                        self._status_kind = "error"

                return SheetStep(effect=_fetch)
        self._reader_entry = entry
        self._reader_scroll = 0
        self._view = "reader"
        return SheetStep()

    def _toggle_group_fold(self, group_id: str) -> None:
        if group_id in self._folded_groups:
            self._folded_groups.discard(group_id)
        else:
            self._folded_groups.add(group_id)
        self._focus = "list"

    def _select_tab(self, idx: int) -> SheetStep[SkillSheetResult | None]:
        self._active_tab = _TAB_SEQUENCE[idx]
        self._focus = "list"
        self._detail_scroll = 0
        self._cursor = self._first_leaf_index(self._build_nodes())
        if (
            self._active_tab == "available"
            and not self._model.catalog_loaded
            and not self._loading_catalog
            and self._fetch_catalog_fn is not None
        ):
            return self._trigger_fetch_catalog()
        return SheetStep()

    # ------------------------------------------------------------------
    # Modal & main input handlers
    # ------------------------------------------------------------------

    def _handle_reader_event(self, event: InputEvent) -> SheetStep[SkillSheetResult | None]:
        self._status = ""
        if is_space_event(event):
            self._reader_scroll += _DETAIL_PAGE_SCROLL
            return SheetStep()

        if isinstance(event, TextEvent):
            ch = event.text.lower()
            if ch in ("v", "q"):
                self._view = "split"
                return SheetStep()
            if ch == "j":
                self._reader_scroll += 1
                return SheetStep()
            if ch == "k":
                self._reader_scroll = max(0, self._reader_scroll - 1)
                return SheetStep()
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name in ("ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            if name in ("escape", "left", "backspace"):
                self._view = "split"
                return SheetStep()
            if name == "ctrl_y":
                return self._copy_current(None)
            if name in ("down", "ctrl_n"):
                self._reader_scroll += 1
                return SheetStep()
            if name in ("up", "ctrl_p"):
                self._reader_scroll = max(0, self._reader_scroll - 1)
                return SheetStep()
            scroll_delta = detail_scroll_delta(
                event,
                line_step=_DETAIL_SCROLL_STEP,
                page_step=_DETAIL_PAGE_SCROLL,
            )
            if scroll_delta is not None:
                self._reader_scroll = max(0, self._reader_scroll + scroll_delta)
                return SheetStep()
            if name == "pagedown":
                self._reader_scroll += _DETAIL_PAGE_SCROLL
                return SheetStep()
            if name == "pageup":
                self._reader_scroll = max(0, self._reader_scroll - _DETAIL_PAGE_SCROLL)
                return SheetStep()
            if name == "home":
                self._reader_scroll = 0
                return SheetStep()
            if name == "end" and self._reader_entry is not None:
                lines = self._build_reader_lines(self._reader_entry, resolve_glyph_set())
                self._reader_scroll = max(0, len(lines) - 1)
                return SheetStep()
        return SheetStep()

    def _handle_custom_input_event(self, event: InputEvent) -> SheetStep[SkillSheetResult | None]:
        self._status = ""
        if isinstance(event, PasteEvent):
            pasted = " ".join(event.text.splitlines()).strip()
            if pasted:
                before = self._custom_buf[: self._custom_caret]
                after = self._custom_buf[self._custom_caret :]
                self._custom_buf = f"{before}{pasted}{after}"
                self._custom_caret += len(pasted)
            return SheetStep()

        if isinstance(event, TextEvent):
            printable = "".join(ch for ch in event.text if ch.isprintable())
            if printable:
                before = self._custom_buf[: self._custom_caret]
                after = self._custom_buf[self._custom_caret :]
                self._custom_buf = f"{before}{printable}{after}"
                self._custom_caret += len(printable)
            return SheetStep()

        if isinstance(event, KeyEvent):
            name = event.name
            if name == "ctrl_c":
                return SheetStep(done=True, result=None)
            if name == "escape":
                self._custom_input_active = False
                self._custom_buf = ""
                self._custom_caret = 0
                return SheetStep()
            if name == "enter":
                return self._trigger_set_registry(self._custom_buf, from_custom_input=True)
            edited = apply_single_line_edit_key(
                self._custom_buf,
                self._custom_caret,
                name,
                clear_all_at_zero_ctrl_u=True,
            )
            if edited is not None:
                self._custom_buf, self._custom_caret, _ = edited
                return SheetStep()
            if name == "ctrl_d":
                return SheetStep(done=True, result=None)
        return SheetStep()

    def _handle_list_shortcut_char(
        self,
        ch: str,
        cur: _SkillRowNode | None,
    ) -> SheetStep[SkillSheetResult | None] | None:
        if ch == "/":
            self._focus = "filter"
            return SheetStep()

        if self._active_tab == "installed":
            if ch == "v" and cur is not None and cur.installed_entry is not None:
                return self._open_reader(cur.installed_entry)
            if ch == "x" and cur is not None and cur.installed_entry is not None:
                return self._arm_remove(cur.installed_entry)
            if ch == "u":
                if not self._model.updates_checked:
                    return self._trigger_check_updates()
                if cur is not None and cur.installed_entry is not None:
                    ent = cur.installed_entry
                    if ent.update_status == "update_available":
                        return self._trigger_apply_update(ent, force=False)
                    if ent.update_status in _DIRTY_STATUSES:
                        self._status = "local modifications — press F to force overwrite"
                        self._status_kind = "warning"
                        return SheetStep()
                    if ent.update_status == "up_to_date":
                        self._status = f"{ent.name} is already up to date"
                        self._status_kind = "info"
                        return SheetStep()
                    if not ent.is_managed_dir or ent.provenance_status != "managed":
                        self._status = f"{ent.name} has no managed upstream source"
                        self._status_kind = "info"
                        return SheetStep()
                    detail = ent.update_detail or ent.update_status or "no update available"
                    self._status = f"{ent.name}: {detail}"
                    self._status_kind = "info"
                    return SheetStep()
                return self._trigger_check_updates()
            if ch == "U":
                if self._model.updatable_count > 0:
                    return self._trigger_apply_update(None, force=False)
                self._status = (
                    "press u to check updates first"
                    if not self._model.updates_checked
                    else "no updatable skills"
                )
                self._status_kind = "info"
                return SheetStep()
            if ch == "F" and cur is not None and cur.installed_entry is not None:
                ent = cur.installed_entry
                if ent.is_managed_dir and (
                    ent.update_status in _DIRTY_STATUSES
                    or ent.update_status == "update_available"
                    or ent.provenance_status == "managed"
                ):
                    return self._trigger_apply_update(ent, force=True)
                self._status = f"{ent.name} cannot be force-updated"
                self._status_kind = "warning"
                return SheetStep()
            if ch == "s" and cur is not None and cur.installed_entry is not None:
                ent = cur.installed_entry
                default_stage = (
                    f"Use the {ent.name} skill from MCP server {ent.mcp_server} "
                    if ent.is_live_mcp and ent.mcp_server
                    else f"Use the {ent.name} skill "
                )
                prefill = (
                    self._stage_skill_fn(ent) if self._stage_skill_fn is not None else default_stage
                )
                return SheetStep(done=True, result=SkillSheetResult(buffer_prefill=prefill))
            return None

        if self._active_tab == "available":
            if ch == "i" and cur is not None and cur.catalog_entry is not None:
                return self._trigger_install(cur.catalog_entry)
            return None

        if self._active_tab == "registries":
            if ch == "n":
                if self._guard_mutation():
                    return SheetStep()
                self._custom_input_active = True
                self._custom_buf = ""
                self._custom_caret = 0
                return SheetStep()
            return None

        return None

    def _should_space_act(self) -> bool:
        return self._query == "" or self._focus == "list" or self._query.endswith(" ")

    def _handle_space_action(self, cur: _SkillRowNode | None) -> None:
        if self._should_space_act():
            if cur is not None:
                if cur.is_group:
                    self._toggle_group_fold(cur.group_id)
                else:
                    self._show_detail = not self._show_detail
                    self._detail_scroll = 0
                    self._focus = "list"
        else:
            self._query += " "
            self._focus = "filter"
            self._cursor = self._first_leaf_index(self._build_nodes())
            self._detail_scroll = 0

    def handle(self, event: InputEvent) -> SheetStep[SkillSheetResult | None]:
        """Process one ``InputEvent`` and return a ``SheetStep``."""
        if self._view == "reader":
            return self._handle_reader_event(event)
        if self._custom_input_active:
            return self._handle_custom_input_event(event)

        # Handle armed remove confirmation before normal dispatch
        if self._confirm_remove is not None:
            if isinstance(event, KeyEvent) and event.name == "focus_row":
                # Leave the selected skill and confirmation tied to the same target.
                return SheetStep()
            target = self._confirm_remove_entry
            self._confirm_remove = None
            self._confirm_remove_entry = None
            if (isinstance(event, KeyEvent) and event.name == "enter") or (
                isinstance(event, TextEvent) and event.text.strip().lower() == "y"
            ):
                if target is not None:
                    return self._trigger_remove(target)
                return SheetStep()
            if isinstance(event, KeyEvent) and event.name in ("ctrl_c", "ctrl_d"):
                return SheetStep(done=True, result=None)
            self._status = "remove cancelled"
            self._status_kind = "info"
            return SheetStep()

        self._status = ""

        if isinstance(event, PasteEvent):
            pasted = " ".join(event.text.splitlines()).strip()
            if self._nav.append_query(pasted):
                self._cursor = self._first_leaf_index(self._build_nodes())
            return SheetStep()

        if isinstance(event, TextEvent):
            # Single-character event while in list focus can trigger tab shortcuts
            if len(event.text) == 1:
                ch = event.text
                if ch == "?" and not self._query:
                    self._show_detail = not self._show_detail
                    self._detail_scroll = 0
                    return SheetStep()
                if ch == " ":
                    self._handle_space_action(self._current_node())
                    return SheetStep()
                if self._focus == "list":
                    shortcut_step = self._handle_list_shortcut_char(ch, self._current_node())
                    if shortcut_step is not None:
                        return shortcut_step
                if ch.isprintable() and self._nav.append_query(ch):
                    self._cursor = self._first_leaf_index(self._build_nodes())
                return SheetStep()

            # Multi-character TextEvent (e.g. batched filter input in tests)
            for ch in event.text:
                if ch == "?" and not self._query:
                    self._show_detail = not self._show_detail
                    self._detail_scroll = 0
                elif ch == " ":
                    self._handle_space_action(self._current_node())
                elif ch.isprintable() and self._nav.append_query(ch):
                    self._cursor = self._first_leaf_index(self._build_nodes())
            return SheetStep()

        if not isinstance(event, KeyEvent):
            return SheetStep()

        name = event.name
        if name == "ctrl_c":
            return SheetStep(done=True, result=None)

        if name == "ctrl_d":
            if self._query:
                return SheetStep()
            return SheetStep(done=True, result=None)

        if name == "escape":
            if self._nav.clear_query():
                self._cursor = self._first_leaf_index(self._build_nodes())
                return SheetStep()
            return SheetStep(done=True, result=None)

        if name == "f1":
            self._show_detail = not self._show_detail
            self._detail_scroll = 0
            return SheetStep()

        if (
            next_tab := step_tab_index(
                _TAB_SEQUENCE.index(self._active_tab),
                len(_TAB_SEQUENCE),
                event,
            )
        ) is not None:
            return self._select_tab(next_tab)

        scroll_delta = detail_scroll_delta(
            event,
            line_step=_DETAIL_SCROLL_STEP,
            page_step=_DETAIL_PAGE_SCROLL,
        )
        if scroll_delta is not None:
            self._detail_scroll = max(0, self._detail_scroll + scroll_delta)
            return SheetStep()

        nodes = self._build_nodes()
        cur = self._current_node(nodes)

        if name == "ctrl_space":
            if cur is not None:
                self._toggle_group_fold(cur.group_id)
            return SheetStep()

        if name == "space":
            self._handle_space_action(cur)
            return SheetStep()

        if self._nav.handle_nav_key(name, len(nodes), row_index=event.row_index):
            return SheetStep()

        handled, mutated = self._nav.handle_filter_key(name)
        if handled:
            if mutated:
                self._cursor = self._first_leaf_index(self._build_nodes())
            return SheetStep()

        if name == "delete":
            if (
                self._active_tab == "installed"
                and cur is not None
                and cur.installed_entry is not None
            ):
                return self._arm_remove(cur.installed_entry)
            return SheetStep()

        if name == "ctrl_r":
            return self._trigger_reload()

        if name == "ctrl_y":
            return self._copy_current(cur)

        if name == "enter":
            if cur is not None and cur.is_group:
                self._toggle_group_fold(cur.group_id)
                return SheetStep()
            if self._active_tab == "installed":
                if cur is not None and cur.installed_entry is not None:
                    return self._open_reader(cur.installed_entry)
                return SheetStep()
            if self._active_tab == "available":
                if not self._model.catalog_loaded and self._fetch_catalog_fn is not None:
                    return self._trigger_fetch_catalog()
                if cur is not None and cur.catalog_entry is not None:
                    return self._trigger_install(cur.catalog_entry)
                return SheetStep()
            if self._active_tab == "registries":
                if cur is not None and cur.registry_entry is not None:
                    return self._trigger_set_registry(cur.registry_entry.key)
                return SheetStep()

        return SheetStep()


__all__ = [
    "SkillCapabilitySheet",
    "SkillSheetResult",
]
