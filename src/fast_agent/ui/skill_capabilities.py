"""Toolkit-neutral skill capability model and builders for ``/skills``.

Shared across live TUI sheets (``SkillCapabilitySheet``) and non-live callers.
Zero Textual, prompt_toolkit, or ``fast_agent.ui.live`` imports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fast_agent.config import Settings, get_settings
from fast_agent.interfaces import ShellRuntimeInfoProvider, ShellRuntimeProvider
from fast_agent.marketplace.update_status import clean_update_status_detail
from fast_agent.skills import SKILLS_DEFAULT
from fast_agent.skills.configuration import (
    format_marketplace_display_url,
    get_marketplace_url,
    resolve_skill_registries,
)
from fast_agent.skills.mcp_registry import McpRegistrySkill, McpSkillRegistry
from fast_agent.skills.models import MarketplaceSkill, SkillUpdateInfo
from fast_agent.skills.provenance import (
    format_revision_short,
    format_skill_provenance_details,
    get_skill_provenance,
)
from fast_agent.skills.registry import (
    SKILL_RESOURCE_DIRECTORIES,
    SkillManifest,
    SkillRegistry,
    merge_skill_manifests,
)
from fast_agent.skills.scope import resolve_skills_management_scope
from fast_agent.skills.source_resolver import MCP_REGISTRY_PREFIX, mcp_registry_source
from fast_agent.utils.path_display import format_home_relative_path
from fast_agent.utils.text import strip_casefold

if TYPE_CHECKING:
    from collections.abc import Sequence

SkillTabKey = Literal["installed", "available", "registries"]
SkillGroupKind = Literal["override", "managed", "discovered", "bundle", "registry", "mcp_registry"]
SkillProvenanceStatus = Literal["managed", "unmanaged", "invalid_metadata", "live_mcp"]
SkillRegistryKind = Literal["marketplace", "mcp", "custom"]

REMOTE_ENVIRONMENT_SKILLS_WARNING = (
    "These are local skills and may not be available in your configured environment. "
    "Use /system to check"
)

_SKILL_TOKEN_SPLIT = re.compile(r"[\s_./:@-]+")
_ANSI_CTRL_RE = re.compile(r"\x1b(?:\][^\x07\x1b]*(?:\x07|\x1b\\)|\[[0-?]*[ -/]*[@-~]|[@-Z\\-_])")
_BODY_PREVIEW_MAX_LINES = 120


def _clean_text(value: str | None, *, multiline: bool = False) -> str:
    if not value:
        return ""
    stripped_esc = _ANSI_CTRL_RE.sub("", value.replace("\r\n", "\n").replace("\r", "\n"))
    if "	" in stripped_esc:
        stripped_esc = stripped_esc.expandtabs(4)
    chars: list[str] = []
    for ch in stripped_esc:
        cp = ord(ch)
        if ch == "\n":
            chars.append("\n" if multiline else " ")
        elif cp >= 0x20 and cp != 0x7F and not (0x80 <= cp <= 0x9F):
            chars.append(ch)
    result = "".join(chars)
    return result.strip("\n").rstrip() if multiline else " ".join(result.split())


def _build_body_preview(raw_body: str, *, max_lines: int = _BODY_PREVIEW_MAX_LINES) -> str:
    cleaned = _clean_text(raw_body, multiline=True)
    if not cleaned:
        return ""
    lines = [line.rstrip() for line in cleaned.splitlines()]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    if len(lines) <= max_lines:
        return "\n".join(lines)
    omitted = len(lines) - max_lines
    kept = lines[:max_lines]
    kept.append(f"… (+{omitted} more lines)")
    return "\n".join(kept)


def _matches_skill_fields(query: str, values: Sequence[str]) -> bool:
    raw = query.strip()
    if not raw:
        return True
    needle = raw.casefold()
    folded_fields = tuple(v.casefold() for v in values if v)
    if not folded_fields:
        return False
    if any(needle in field_val for field_val in folded_fields):
        return True
    query_parts = [part for part in _SKILL_TOKEN_SPLIT.split(needle) if part]
    if not query_parts:
        return True
    candidate_tokens = [
        tok for field_val in folded_fields for tok in _SKILL_TOKEN_SPLIT.split(field_val) if tok
    ]
    return all(
        any(tok.startswith(part) for tok in candidate_tokens)
        or any(part in field_val for field_val in folded_fields)
        for part in query_parts
    )


def format_compact_skill_path(path: Path, *, cwd: Path | None = None) -> str:
    """Format ``path`` compactly relative to ``cwd`` or ``~`` for group headers."""
    expanded = path.expanduser()
    try:
        resolved = expanded.resolve()
    except OSError:
        resolved = expanded

    try:
        base = (cwd or Path.cwd()).expanduser().resolve()
        rel = resolved.relative_to(base)
        rel_posix = rel.as_posix()
        return "." if rel_posix == "." else rel_posix
    except (OSError, ValueError):
        pass

    home_rel = format_home_relative_path(resolved)
    if home_rel.startswith("~"):
        return home_rel
    return resolved.as_posix()


def _compact_revision(revision: str | None) -> str | None:
    if not revision or not revision.strip():
        return None
    trimmed = revision.strip()
    if trimmed.startswith("sha256:") and len(trimmed) > 15:
        return trimmed[:14]
    short = format_revision_short(trimmed)
    return None if short == "?" else short


def _extract_mcp_server_name(selector: str | None) -> str | None:
    if not selector:
        return None
    raw = selector.strip()
    if raw.startswith(MCP_REGISTRY_PREFIX):
        name = raw[len(MCP_REGISTRY_PREFIX) :].strip()
        return name or None
    if raw.startswith("mcp:"):
        name = raw[4:].strip()
        return name or None
    return None


def _short_registry_group_label(display_url: str) -> str:
    prefix = "https://github.com/"
    if display_url.startswith(prefix):
        tail = display_url[len(prefix) :].strip("/")
        if tail:
            return tail
    return display_url or "catalog"


def _detect_resource_dirs(skill_dir: Path) -> tuple[str, ...]:
    if not skill_dir.exists() or not skill_dir.is_dir():
        return ()
    found: list[str] = []
    for subdir_name in SKILL_RESOURCE_DIRECTORIES:
        candidate = skill_dir / subdir_name
        if candidate.exists() and candidate.is_dir():
            found.append(subdir_name)
    return tuple(found)


def _has_remote_shell_runtime(agent_obj: object) -> bool:
    if not isinstance(agent_obj, ShellRuntimeProvider):
        return False
    runtime = agent_obj.shell_runtime
    if not isinstance(runtime, ShellRuntimeInfoProvider):
        return False
    return runtime.runtime_info().kind != "local"


@dataclass(frozen=True, slots=True)
class InstalledSkillEntry:
    """One installed or discovered ``SKILL.md`` manifest row."""

    name: str
    description: str
    body_preview: str
    manifest_path: Path
    skill_dir: Path
    group_key: str
    is_managed_dir: bool
    is_override: bool = False
    active_for_agent: bool = True
    provenance_status: SkillProvenanceStatus = "unmanaged"
    provenance_summary: str = ""
    installed_detail: str | None = None
    installed_revision: str | None = None
    source_origin: Literal["remote", "local", "mcp", "web"] | None = None
    resource_dirs: tuple[str, ...] = ()
    update_status: str | None = None
    update_detail: str | None = None
    available_revision: str | None = None
    remote_uri: str | None = None
    mcp_server: str | None = None
    mcp_skill_loaded: bool = False
    mcp_skill_active: bool = False

    @property
    def is_live_mcp(self) -> bool:
        return self.provenance_status == "live_mcp"

    @property
    def inactive_label(self) -> str:
        return "disabled" if self.is_live_mcp else "shadowed"

    def matches(self, query: str) -> bool:
        """Multi-word case-insensitive match across metadata, provenance, resources, and update status."""
        return _matches_skill_fields(
            query,
            (
                self.name,
                self.description,
                self.group_key,
                self.provenance_status,
                self.provenance_summary,
                self.source_origin or "",
                " ".join(self.resource_dirs),
                self.update_status or "",
                "active" if self.active_for_agent else self.inactive_label,
            ),
        )


@dataclass(frozen=True, slots=True)
class InstalledSkillGroup:
    """One directory or agent-override group of ``InstalledSkillEntry`` items."""

    key: str
    kind: SkillGroupKind
    directory: Path | None
    entries: tuple[InstalledSkillEntry, ...]
    exists: bool = True


@dataclass(frozen=True, slots=True)
class CatalogSkillEntry:
    """One installable skill entry from the active marketplace or MCP registry."""

    name: str
    description: str
    source_label: str
    repo_subdir: str
    bundle_name: str | None
    bundle_description: str | None
    installed: bool
    update_available: bool = False
    catalog_item: Any = None

    def matches(self, query: str) -> bool:
        """Multi-word case-insensitive match across catalog name, description, bundle, and path."""
        return _matches_skill_fields(
            query,
            (
                self.name,
                self.description,
                self.source_label,
                self.repo_subdir,
                self.bundle_name or "",
                self.bundle_description or "",
                "installed" if self.installed else "available",
            ),
        )


@dataclass(frozen=True, slots=True)
class CatalogSkillGroup:
    """One bundle or registry group of ``CatalogSkillEntry`` items."""

    key: str
    description: str
    entries: tuple[CatalogSkillEntry, ...]


@dataclass(frozen=True, slots=True)
class SkillRegistryEntry:
    """One selectable marketplace, custom, or MCP skill registry."""

    key: str
    display_name: str
    kind: SkillRegistryKind
    active: bool
    skill_count: int | None = None
    description: str = ""

    def matches(self, query: str) -> bool:
        """Multi-word case-insensitive match across registry name, key, kind, and description."""
        return _matches_skill_fields(
            query,
            (
                self.display_name,
                self.key,
                self.kind,
                self.description,
                "active" if self.active else "",
            ),
        )


@dataclass(frozen=True, slots=True)
class SkillCapabilityModel:
    """Immutable snapshot of installed skills, available catalog, and registries."""

    installed_groups: tuple[InstalledSkillGroup, ...]
    managed_directory: Path
    managed_directory_display: str
    managed_source: str
    has_agent_override: bool
    remote_env_warning: str | None
    active_registry_url: str
    active_registry_display: str
    registries: tuple[SkillRegistryEntry, ...]
    catalog_groups: tuple[CatalogSkillGroup, ...] = ()
    catalog_loaded: bool = False
    catalog_error: str | None = None
    updates_checked: bool = False

    @property
    def installed_entries(self) -> tuple[InstalledSkillEntry, ...]:
        """All installed/discovered entries flattened across groups."""
        return tuple(entry for group in self.installed_groups for entry in group.entries)

    @property
    def catalog_entries(self) -> tuple[CatalogSkillEntry, ...]:
        """All catalog entries flattened across groups."""
        return tuple(entry for group in self.catalog_groups for entry in group.entries)

    @property
    def installed_count(self) -> int:
        return len(self.installed_entries)

    @property
    def active_count(self) -> int:
        seen_paths: set[Path] = set()
        for entry in self.installed_entries:
            if entry.active_for_agent:
                seen_paths.add(entry.manifest_path)
        return len(seen_paths)

    @property
    def catalog_count(self) -> int:
        return len(self.catalog_entries)

    @property
    def updatable_count(self) -> int:
        seen_dirs: set[Path] = set()
        for entry in self.installed_entries:
            if entry.is_managed_dir and entry.update_status == "update_available":
                seen_dirs.add(entry.skill_dir)
        return len(seen_dirs)

    def with_catalog(
        self,
        catalog_entries: Sequence[Any] | None,
        *,
        error: str | None = None,
        active_registry_url: str | None = None,
    ) -> SkillCapabilityModel:
        """Return a new model with updated catalog groups and registry counts."""
        next_url = active_registry_url or self.active_registry_url
        next_mcp = _extract_mcp_server_name(next_url)
        next_display = (
            f"mcp-server {next_mcp}"
            if next_mcp is not None
            else format_marketplace_display_url(next_url)
        )
        cleaned_err = _clean_text(error) if error else None
        if cleaned_err:
            return replace(
                self,
                active_registry_url=next_url,
                active_registry_display=next_display,
                catalog_groups=(),
                catalog_loaded=False,
                catalog_error=cleaned_err,
            )

        items = () if catalog_entries is None else catalog_entries
        built_groups = _build_catalog_groups(
            items,
            installed_entries=self.installed_entries,
            active_registry_url=next_url,
            active_registry_display=next_display,
        )
        total_skills = sum(len(g.entries) for g in built_groups)
        recomputed: list[SkillRegistryEntry] = []
        found_active = False
        for reg in self.registries:
            if reg.kind == "custom" and next_url != reg.key:
                continue
            reg_mcp = _extract_mcp_server_name(reg.key)
            is_act = (
                (next_mcp is not None and reg_mcp == next_mcp)
                if next_mcp is not None
                else (reg_mcp is None and reg.display_name == next_display)
            )
            if is_act:
                found_active = True
            recomputed.append(
                replace(
                    reg,
                    active=is_act,
                    skill_count=total_skills
                    if (is_act and catalog_entries is not None)
                    else reg.skill_count,
                )
            )
        if not found_active and next_url.strip():
            recomputed.insert(
                0,
                SkillRegistryEntry(
                    key=next_url,
                    display_name=next_display or next_url,
                    kind="custom",
                    active=True,
                    skill_count=total_skills if catalog_entries is not None else None,
                    description="active custom skill source",
                ),
            )
        updated_registries = tuple(recomputed)
        return replace(
            self,
            active_registry_url=next_url,
            active_registry_display=next_display,
            registries=updated_registries,
            catalog_groups=built_groups,
            catalog_loaded=catalog_entries is not None,
            catalog_error=None,
        )

    def with_updates(self, updates: Sequence[SkillUpdateInfo]) -> SkillCapabilityModel:
        """Return a new model with ``SkillUpdateInfo`` statuses applied to installed skills."""
        updated_groups = _apply_updates_to_groups(self.installed_groups, updates)
        flat_installed = tuple(e for g in updated_groups for e in g.entries)
        updatable_names = {
            strip_casefold(e.name) for e in flat_installed if e.update_status == "update_available"
        }
        refreshed_catalog = tuple(
            CatalogSkillGroup(
                key=cg.key,
                description=cg.description,
                entries=tuple(
                    replace(
                        ce,
                        update_available=ce.installed
                        and strip_casefold(ce.name) in updatable_names,
                    )
                    for ce in cg.entries
                ),
            )
            for cg in self.catalog_groups
        )
        return replace(
            self,
            installed_groups=updated_groups,
            catalog_groups=refreshed_catalog,
            updates_checked=True,
        )


def _apply_updates_to_groups(
    groups: Sequence[InstalledSkillGroup],
    updates: Sequence[SkillUpdateInfo],
) -> tuple[InstalledSkillGroup, ...]:
    by_dir: dict[Path, SkillUpdateInfo] = {}
    by_name: dict[str, SkillUpdateInfo] = {}
    for info in updates:
        try:
            resolved_dir = info.skill_dir.resolve()
        except OSError:
            resolved_dir = info.skill_dir
        by_dir[resolved_dir] = info
        by_name[strip_casefold(info.name)] = info

    out_groups: list[InstalledSkillGroup] = []
    for group in groups:
        new_entries: list[InstalledSkillEntry] = []
        for entry in group.entries:
            try:
                entry_dir = entry.skill_dir.resolve()
            except OSError:
                entry_dir = entry.skill_dir
            matched = by_dir.get(entry_dir)
            if matched is None and entry.is_managed_dir:
                matched = by_name.get(strip_casefold(entry.name))
            if matched is not None:
                new_entries.append(
                    replace(
                        entry,
                        update_status=matched.status,
                        update_detail=clean_update_status_detail(matched.detail),
                        available_revision=_compact_revision(matched.available_revision),
                    )
                )
            else:
                new_entries.append(entry)
        out_groups.append(replace(group, entries=tuple(new_entries)))
    return tuple(out_groups)


def _manifest_to_installed_entry(
    manifest: SkillManifest,
    *,
    group_key: str,
    managed_dir_resolved: Path,
    is_override: bool,
    active_for_agent: bool,
) -> InstalledSkillEntry:
    manifest_path = Path(manifest.path)
    skill_dir = manifest_path.parent if manifest_path.is_file() else manifest_path
    try:
        resolved_parent = skill_dir.parent.resolve()
        resolved_manifest = manifest_path.resolve()
        resolved_skill_dir = skill_dir.resolve()
    except OSError:
        resolved_parent = skill_dir.parent
        resolved_manifest = manifest_path
        resolved_skill_dir = skill_dir

    is_managed_dir = resolved_parent == managed_dir_resolved
    provenance = get_skill_provenance(resolved_skill_dir)
    prov_detail, installed_detail = format_skill_provenance_details(resolved_skill_dir)
    source = provenance.source
    installed_rev = _compact_revision(source.installed_revision) if source is not None else None
    source_origin = source.source_origin if source is not None else None
    prov_summary = prov_detail if provenance.status == "managed" else provenance.summary

    return InstalledSkillEntry(
        name=_clean_text(manifest.name) or resolved_skill_dir.name,
        description=_clean_text(manifest.description),
        body_preview=_build_body_preview(manifest.body),
        manifest_path=resolved_manifest,
        skill_dir=resolved_skill_dir,
        group_key=group_key,
        is_managed_dir=is_managed_dir,
        is_override=is_override,
        active_for_agent=active_for_agent,
        provenance_status=provenance.status,
        provenance_summary=_clean_text(prov_summary),
        installed_detail=_clean_text(installed_detail) if installed_detail else None,
        installed_revision=installed_rev,
        source_origin=source_origin,
        resource_dirs=_detect_resource_dirs(resolved_skill_dir),
    )


def _build_catalog_groups(
    raw_entries: Sequence[Any],
    *,
    installed_entries: Sequence[InstalledSkillEntry],
    active_registry_url: str,
    active_registry_display: str,
) -> tuple[CatalogSkillGroup, ...]:
    installed_keys: set[str] = set()
    updatable_keys: set[str] = set()
    for inst in installed_entries:
        if inst.is_live_mcp:
            continue
        folded_name = strip_casefold(inst.name)
        installed_keys.add(folded_name)
        if inst.is_managed_dir:
            installed_keys.add(strip_casefold(inst.skill_dir.name))
        if inst.update_status == "update_available":
            updatable_keys.add(folded_name)

    default_group_label = _short_registry_group_label(active_registry_display)
    buckets: dict[str, list[CatalogSkillEntry]] = {}
    bucket_descs: dict[str, str] = {}

    for item in raw_entries:
        if isinstance(item, CatalogSkillEntry):
            is_inst = strip_casefold(item.name) in installed_keys
            entry = replace(
                item,
                installed=is_inst,
                update_available=is_inst and strip_casefold(item.name) in updatable_keys,
            )
            g_key = entry.bundle_name or _short_registry_group_label(entry.source_label)
            g_desc = entry.bundle_description or ""
        elif isinstance(item, MarketplaceSkill):
            install_key = strip_casefold(item.install_dir_name)
            name_key = strip_casefold(item.name)
            is_inst = name_key in installed_keys or install_key in installed_keys
            src_lbl = format_marketplace_display_url(
                item.source_url or item.repo_url or active_registry_url
            )
            b_name = _clean_text(item.bundle_name) or None
            b_desc = _clean_text(item.bundle_description) or None
            entry = CatalogSkillEntry(
                name=_clean_text(item.name),
                description=_clean_text(item.description),
                source_label=src_lbl or active_registry_display,
                repo_subdir=_clean_text(item.repo_subdir),
                bundle_name=b_name,
                bundle_description=b_desc,
                installed=is_inst,
                update_available=is_inst and name_key in updatable_keys,
                catalog_item=item,
            )
            g_key = b_name or _short_registry_group_label(entry.source_label)
            g_desc = b_desc or ""
        elif isinstance(item, McpRegistrySkill):
            name_key = strip_casefold(item.name)
            is_inst = name_key in installed_keys
            src_lbl = f"mcp://{item.server_name}"
            entry = CatalogSkillEntry(
                name=_clean_text(item.name),
                description=_clean_text(item.description),
                source_label=src_lbl,
                repo_subdir=_clean_text(item.uri),
                bundle_name=None,
                bundle_description=None,
                installed=is_inst,
                update_available=is_inst and name_key in updatable_keys,
                catalog_item=item,
            )
            g_key = f"mcp:{item.server_name}"
            g_desc = ""
        else:
            raw_name = _clean_text(getattr(item, "name", ""))
            if not raw_name:
                continue
            name_key = strip_casefold(raw_name)
            raw_install_dir = getattr(item, "install_dir_name", None)
            is_inst = name_key in installed_keys or (
                isinstance(raw_install_dir, str)
                and strip_casefold(raw_install_dir) in installed_keys
            )
            raw_src = getattr(item, "source_url", None) or active_registry_url
            src_lbl = (
                format_marketplace_display_url(str(raw_src)) if raw_src else default_group_label
            )
            b_name = _clean_text(getattr(item, "bundle_name", None)) or None
            b_desc = _clean_text(getattr(item, "bundle_description", None)) or None
            raw_subdir = (
                getattr(item, "repo_subdir", None)
                or getattr(item, "repo_path", None)
                or getattr(item, "uri", None)
                or ""
            )
            entry = CatalogSkillEntry(
                name=raw_name,
                description=_clean_text(getattr(item, "description", None)),
                source_label=src_lbl or active_registry_display,
                repo_subdir=_clean_text(str(raw_subdir)),
                bundle_name=b_name,
                bundle_description=b_desc,
                installed=is_inst,
                update_available=is_inst and name_key in updatable_keys,
                catalog_item=item,
            )
            g_key = b_name or _short_registry_group_label(entry.source_label)
            g_desc = b_desc or ""

        buckets.setdefault(g_key, []).append(entry)
        if g_desc and not bucket_descs.get(g_key):
            bucket_descs[g_key] = g_desc

    return tuple(
        CatalogSkillGroup(
            key=key,
            description=bucket_descs.get(key, ""),
            entries=tuple(entries),
        )
        for key, entries in buckets.items()
    )


def _build_registry_entries(
    *,
    resolved_settings: Settings,
    active_url: str,
    active_display: str,
    mcp_registries: Sequence[Any],
    active_catalog_count: int | None,
) -> tuple[SkillRegistryEntry, ...]:
    configured_urls = [
        url
        for url in resolve_skill_registries(resolved_settings)
        if _extract_mcp_server_name(url) is None
    ]
    active_mcp_server = _extract_mcp_server_name(active_url)

    entries: list[SkillRegistryEntry] = []
    matched_active = False

    for url in configured_urls:
        disp = format_marketplace_display_url(url)
        is_active = active_mcp_server is None and disp == active_display
        if is_active:
            matched_active = True
        entries.append(
            SkillRegistryEntry(
                key=url,
                display_name=disp or url,
                kind="marketplace",
                active=is_active,
                skill_count=active_catalog_count if is_active else None,
                description="configured skill registry",
            )
        )

    mcp_entries: list[SkillRegistryEntry] = []
    for reg in mcp_registries:
        if isinstance(reg, McpSkillRegistry):
            srv_name = reg.server_name
            disp = reg.display_name
            cnt: int | None = len(reg.skills)
        else:
            srv_name = str(getattr(reg, "server_name", "")).strip()
            if not srv_name:
                continue
            disp = str(getattr(reg, "display_name", f"mcp-server {srv_name}"))
            raw_skills = getattr(reg, "skills", None)
            cnt = len(raw_skills) if isinstance(raw_skills, (list, tuple)) else None
        is_active = active_mcp_server == srv_name
        if is_active:
            matched_active = True
            if active_catalog_count is not None:
                cnt = active_catalog_count
        mcp_entries.append(
            SkillRegistryEntry(
                key=mcp_registry_source(srv_name),
                display_name=_clean_text(disp),
                kind="mcp",
                active=is_active,
                skill_count=cnt,
                description=f"MCP server skills extension ({srv_name})",
            )
        )

    if not matched_active and active_url.strip():
        custom_entry = SkillRegistryEntry(
            key=active_url,
            display_name=active_display or active_url,
            kind="custom",
            active=True,
            skill_count=active_catalog_count,
            description="active custom skill source",
        )
        entries.insert(0, custom_entry)

    entries.extend(mcp_entries)
    return tuple(entries)


def build_skill_capability_model(
    settings: Any = None,
    agent_obj: Any = None,
    *,
    active_registry_url: str | None = None,
    mcp_registries: Sequence[Any] = (),
    catalog_entries: Sequence[Any] | None = None,
    catalog_error: str | None = None,
    updates: Sequence[SkillUpdateInfo] | None = None,
    managed_directory_override: str | Path | None = None,
    cwd: Path | None = None,
) -> SkillCapabilityModel:
    """Build an immutable ``SkillCapabilityModel`` from settings, agent state, and sources."""
    base_cwd = (cwd or Path.cwd()).expanduser().resolve()
    resolved_settings: Settings = settings if isinstance(settings, Settings) else get_settings()

    scope = resolve_skills_management_scope(
        resolved_settings,
        cwd=base_cwd,
        managed_directory_override=managed_directory_override,
    )
    managed_dir_resolved = scope.managed_directory.expanduser().resolve()
    managed_display = format_compact_skill_path(managed_dir_resolved, cwd=base_cwd)

    explicitly_configured_dirs: set[Path] = set()
    if resolved_settings.skills.directories:
        for raw_dir in resolved_settings.skills.directories:
            p = Path(raw_dir).expanduser()
            resolved_p = (base_cwd / p).resolve() if not p.is_absolute() else p.resolve()
            explicitly_configured_dirs.add(resolved_p)

    # Check per-agent explicit config.skills override
    agent_cfg = getattr(agent_obj, "config", None)
    has_agent_override = (
        agent_cfg is not None
        and hasattr(agent_cfg, "skills")
        and agent_cfg.skills is not SKILLS_DEFAULT
    )
    override_manifests: list[SkillManifest] = (
        list(getattr(agent_cfg, "skill_manifests", None) or []) if has_agent_override else []
    )

    # Load manifests per discovered directory in discovery order
    seen_dirs: set[Path] = set()
    ordered_discovered: list[Path] = []
    for directory in scope.discovered_directories:
        resolved_dir = directory.expanduser().resolve()
        if resolved_dir not in seen_dirs:
            seen_dirs.add(resolved_dir)
            ordered_discovered.append(resolved_dir)

    manifests_by_dir: dict[Path, list[SkillManifest]] = {}
    all_discovered_in_load_order: list[SkillManifest] = []
    for resolved_dir in ordered_discovered:
        loaded = SkillRegistry.load_directory(resolved_dir) if resolved_dir.exists() else []
        manifests_by_dir[resolved_dir] = loaded
        all_discovered_in_load_order.extend(loaded)

    if has_agent_override:
        winning_manifests, _ = merge_skill_manifests(override_manifests)
    else:
        winning_manifests, _ = merge_skill_manifests(all_discovered_in_load_order)

    active_manifest_paths: set[Path] = set()
    for wm in winning_manifests:
        try:
            active_manifest_paths.add(Path(wm.path).resolve())
        except OSError:
            active_manifest_paths.add(Path(wm.path))

    groups: list[InstalledSkillGroup] = []

    if has_agent_override:
        override_entries = tuple(
            _manifest_to_installed_entry(
                m,
                group_key="agent override",
                managed_dir_resolved=managed_dir_resolved,
                is_override=True,
                active_for_agent=Path(m.path).resolve() in active_manifest_paths,
            )
            for m in override_manifests
        )
        groups.append(
            InstalledSkillGroup(
                key="agent override",
                kind="override",
                directory=None,
                entries=override_entries,
                exists=True,
            )
        )

    # Managed directory group is always included first among directory groups
    managed_manifests = manifests_by_dir.get(
        managed_dir_resolved,
        SkillRegistry.load_directory(managed_dir_resolved) if managed_dir_resolved.exists() else [],
    )
    managed_entries = tuple(
        _manifest_to_installed_entry(
            m,
            group_key=managed_display,
            managed_dir_resolved=managed_dir_resolved,
            is_override=False,
            active_for_agent=Path(m.path).resolve() in active_manifest_paths,
        )
        for m in managed_manifests
    )
    groups.append(
        InstalledSkillGroup(
            key=managed_display,
            kind="managed",
            directory=managed_dir_resolved,
            entries=managed_entries,
            exists=managed_dir_resolved.exists(),
        )
    )

    for resolved_dir in ordered_discovered:
        if resolved_dir == managed_dir_resolved:
            continue
        dir_manifests = manifests_by_dir.get(resolved_dir, [])
        if not dir_manifests and resolved_dir not in explicitly_configured_dirs:
            continue
        disp = format_compact_skill_path(resolved_dir, cwd=base_cwd)
        dir_entries = tuple(
            _manifest_to_installed_entry(
                m,
                group_key=disp,
                managed_dir_resolved=managed_dir_resolved,
                is_override=False,
                active_for_agent=Path(m.path).resolve() in active_manifest_paths,
            )
            for m in dir_manifests
        )
        groups.append(
            InstalledSkillGroup(
                key=disp,
                kind="discovered",
                directory=resolved_dir,
                entries=dir_entries,
                exists=resolved_dir.exists(),
            )
        )

    # Keep disabled entries visible for management, but only count skills this
    # agent could use. A registry may advertise more than runtime policy allows.
    runtime_registries = getattr(agent_obj, "runtime_mcp_skill_registries", None)
    available_mcp = (
        {(reg.server_name, skill.uri) for reg in runtime_registries() for skill in reg.skills}
        if callable(runtime_registries)
        else None
    )
    mcp_runtime = getattr(getattr(agent_obj, "aggregator", None), "mcp_skills", None)
    for reg in mcp_registries:
        server_name = getattr(reg, "server_name", None)
        reg_skills = getattr(reg, "skills", None) or ()
        if not server_name or not reg_skills:
            continue
        group_key = f"mcp:{server_name}"
        ordered_reg_skills = sorted(
            reg_skills,
            key=lambda s: (str(getattr(s, "name", "")).casefold(), str(getattr(s, "uri", ""))),
        )
        mcp_entries_list: list[InstalledSkillEntry] = []
        for s in ordered_reg_skills:
            skill_uri = str(getattr(s, "uri", ""))
            cached_md: str | None = None
            is_active = False
            if mcp_runtime is not None:
                cached_fn = getattr(mcp_runtime, "cached_skill_markdown", None)
                if callable(cached_fn):
                    cached_md = cached_fn(str(server_name), skill_uri)
                active_fn = getattr(mcp_runtime, "is_skill_active", None)
                if callable(active_fn):
                    is_active = bool(active_fn(str(server_name), skill_uri))
            body_preview = ""
            if isinstance(cached_md, str) and cached_md.strip():
                try:
                    import frontmatter as _fm

                    parsed_md = _fm.loads(cached_md)
                    body_preview = _clean_text(str(parsed_md.content or ""), multiline=True)
                except Exception:
                    body_preview = _clean_text(cached_md, multiline=True)
            mcp_entries_list.append(
                InstalledSkillEntry(
                    name=_clean_text(str(getattr(s, "name", ""))),
                    description=_clean_text(str(getattr(s, "description", ""))),
                    body_preview=body_preview,
                    manifest_path=Path(skill_uri),
                    skill_dir=Path(skill_uri),
                    group_key=group_key,
                    is_managed_dir=False,
                    is_override=False,
                    active_for_agent=(
                        (server_name, skill_uri) in available_mcp
                        if available_mcp is not None
                        else bool(getattr(agent_cfg, "mcp_skills", True))
                    ),
                    provenance_status="live_mcp",
                    provenance_summary=f"mcp-server {server_name} (live)",
                    source_origin="mcp",
                    remote_uri=skill_uri,
                    mcp_server=str(server_name),
                    mcp_skill_loaded=cached_md is not None,
                    mcp_skill_active=is_active,
                )
            )
        mcp_entries = tuple(mcp_entries_list)
        groups.append(
            InstalledSkillGroup(
                key=group_key,
                kind="mcp_registry",
                directory=None,
                entries=mcp_entries,
                exists=True,
            )
        )

    resolved_active_url = active_registry_url or get_marketplace_url(resolved_settings)
    active_mcp = _extract_mcp_server_name(resolved_active_url)
    active_display = (
        f"mcp-server {active_mcp}"
        if active_mcp is not None
        else format_marketplace_display_url(resolved_active_url)
    )

    active_catalog_count = (
        len(catalog_entries) if (catalog_entries is not None and not catalog_error) else None
    )
    registries = _build_registry_entries(
        resolved_settings=resolved_settings,
        active_url=resolved_active_url,
        active_display=active_display,
        mcp_registries=mcp_registries,
        active_catalog_count=active_catalog_count,
    )

    remote_warning = (
        REMOTE_ENVIRONMENT_SKILLS_WARNING if _has_remote_shell_runtime(agent_obj) else None
    )

    model = SkillCapabilityModel(
        installed_groups=tuple(groups),
        managed_directory=managed_dir_resolved,
        managed_directory_display=managed_display,
        managed_source=scope.management_source,
        has_agent_override=has_agent_override,
        remote_env_warning=remote_warning,
        active_registry_url=resolved_active_url,
        active_registry_display=active_display,
        registries=registries,
    )

    if catalog_error is not None or catalog_entries is not None:
        model = model.with_catalog(catalog_entries, error=catalog_error)

    if updates is not None:
        model = model.with_updates(updates)

    return model


__all__ = [
    "CatalogSkillEntry",
    "CatalogSkillGroup",
    "InstalledSkillEntry",
    "InstalledSkillGroup",
    "REMOTE_ENVIRONMENT_SKILLS_WARNING",
    "SkillCapabilityModel",
    "SkillGroupKind",
    "SkillProvenanceStatus",
    "SkillRegistryEntry",
    "SkillRegistryKind",
    "SkillTabKey",
    "build_skill_capability_model",
    "format_compact_skill_path",
]
