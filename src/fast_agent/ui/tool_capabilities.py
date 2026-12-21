"""Toolkit-neutral tool capability model and Python stub reflow helpers.

Shared across live TUI sheets (``ToolCapabilitySheet``) and legacy/other pickers.
Zero Textual, prompt_toolkit, or ``ui.live`` imports.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fast_agent.commands.tool_summaries import (
    ProviderToolSummary,
    ToolsListing,
    ToolSummary,
    provider_tool_status_label,
)
from fast_agent.ptc.catalog import LOCAL_SOURCE
from fast_agent.ptc.mentions import tool_mention_names
from fast_agent.tools.tool_surface import SurfaceTool, ToolExposure, ToolSurface

if TYPE_CHECKING:
    from collections.abc import Collection, Sequence

    from fast_agent.command_actions.runtime import PluginToolsState
    from fast_agent.mcp.definition_tags import ServerToolCacheState

Tier = Literal["sent", "callable", "searchable", "provider"]
GroupKind = Literal["sent", "mcp", "plugin", "card", "local", "builtin", "provider"]

_WORD_SEPARATORS = re.compile(r"[\s_/-]+")
_NON_MCP_SOURCES = frozenset({"local", "builtin", "card", "agents", "sent", "provider"})
_KIND_ORDER: dict[GroupKind, int] = {
    "sent": 0,
    "mcp": 1,
    "plugin": 2,
    "card": 3,
    "local": 4,
    "builtin": 5,
    "provider": 6,
}


@dataclass(frozen=True, slots=True)
class ToolEntry:
    """One tool row across ``sent``, ``callable``, ``searchable``, and ``provider`` tiers."""

    tier: Tier
    name: str
    python_name: str | None
    source: str
    description: str
    stub: str
    stub_tokens: int
    context_tokens: int
    seen: bool
    deferred: bool
    discovered: bool
    in_draft: bool
    enabled: bool = True
    direct_reason: str = ""
    provider_status: str = ""
    late: bool = False
    call_count: int = 0
    changed: bool = False

    @property
    def stageable(self) -> bool:
        """Whether this entry can be staged as a ``^tool:`` mention."""
        return (
            self.enabled
            and self.python_name is not None
            and self.tier in ("callable", "searchable")
        )

    @property
    def stub_in_context(self) -> bool:
        """Upfront stubs live in the sandbox description, not the conversation."""
        return (
            self.stageable and not self.changed and (self.seen or not (self.deferred or self.late))
        )

    @property
    def net_tokens(self) -> int:
        """Net prompt tokens added to the next request when staging this entry."""
        return self.stub_tokens if (self.deferred and not self.seen) else 0

    def matches(self, query: str) -> bool:
        """Multi-word case-insensitive match across name, python_name, source, tier, description."""
        if not query or not query.strip():
            return True
        needle = query.casefold().strip()
        fields = tuple(
            value.casefold()
            for value in (
                self.name,
                self.python_name or "",
                self.source,
                self.tier,
                self.description,
            )
            if value
        )
        if any(needle in value for value in fields):
            return True
        terms = [term for term in _WORD_SEPARATORS.split(needle) if term]
        words = [word for value in fields for word in _WORD_SEPARATORS.split(value) if word]
        return bool(terms) and all(any(word.startswith(term) for word in words) for term in terms)


@dataclass(frozen=True, slots=True)
class ToolGroup:
    """One source group of ``ToolEntry`` items (e.g. MCP server, plugin, local, sent)."""

    key: str
    kind: GroupKind
    entries: tuple[ToolEntry, ...]
    cache: ServerToolCacheState | None = None
    plugin: PluginToolsState | None = None


@dataclass(frozen=True, slots=True)
class ToolCapabilityModel:
    """Immutable tool capability snapshot consumed by interactive tool sheets."""

    groups: tuple[ToolGroup, ...]
    surface_tokens: int
    searchable_tokens: int
    code_tool: str | None

    @property
    def entries(self) -> tuple[ToolEntry, ...]:
        """All tool entries flattened across groups."""
        return tuple(entry for group in self.groups for entry in group.entries)

    @property
    def is_empty(self) -> bool:
        return not self.groups

    @property
    def has_deferred(self) -> bool:
        return any(entry.deferred and entry.stageable for entry in self.entries)

    @property
    def has_callable(self) -> bool:
        return any(entry.tier == "callable" and entry.stageable for entry in self.entries)


@dataclass(frozen=True, slots=True)
class ToolStagingResult:
    """Diff of ``^tool:`` mentions staged/unstaged during a tool capability sheet session."""

    added: tuple[str, ...]
    removed: tuple[str, ...]


def _classify_programmatic_source(
    source: str,
    *,
    is_mcp_hint: bool,
    cache_by_server: dict[str, ServerToolCacheState],
) -> GroupKind:
    lowered = source.casefold()
    if source in cache_by_server or is_mcp_hint:
        return "mcp"
    if lowered == "card":
        return "card"
    if lowered == "builtin":
        return "builtin"
    if lowered in ("local", "agents"):
        return "local"
    if lowered not in _NON_MCP_SOURCES:
        return "mcp"
    return "local"


def _summary_sent_stub(summary: ToolSummary, st: SurfaceTool | None) -> str:
    if st is not None and (st.stub or st.signature):
        return st.stub or st.signature or summary.name
    if summary.signature:
        return summary.signature
    if summary.args:
        return f"def {summary.name}({', '.join(summary.args)})"
    return summary.template or summary.name


def build_tool_capability_model(
    listing: ToolsListing | None,
    surface: ToolSurface | None,
    *,
    discovered: Collection[str] = (),
    draft: str = "",
    cache_states: Sequence[ServerToolCacheState] = (),
    plugin_states: Sequence[PluginToolsState] = (),
) -> ToolCapabilityModel:
    """Build a unified ``ToolCapabilityModel`` from ``listing`` and/or ``surface``.

    Works cleanly when given both ``(listing, surface)``, only ``listing``, or only ``surface``.
    Pre-populates ``in_draft`` from ``tool_mention_names(draft)`` and includes disabled plugin
    groups from ``plugin_states`` as dim non-stageable rows so users can inspect and enable them.
    """
    discovered_set = set(discovered)
    draft_names = set(tool_mention_names(draft))
    cache_by_server = {c.server_name: c for c in cache_states}
    plugin_by_name = {p.plugin_name: p for p in plugin_states}
    tool_to_plugin: dict[str, PluginToolsState] = {}
    for p_state in plugin_states:
        for t_name in p_state.tool_names:
            tool_to_plugin[t_name] = p_state

    surface_by_py: dict[str, SurfaceTool] = {}
    surface_by_name: dict[str, SurfaceTool] = {}
    if surface is not None:
        for st in surface.tools:
            surface_by_name[st.tool.name] = st
            if st.python_name:
                surface_by_py[st.python_name] = st

    # Group buckets: key -> (kind, list[ToolEntry])
    grouped: dict[tuple[GroupKind, str], list[ToolEntry]] = {}

    def _add(kind: GroupKind, group_key: str, entry: ToolEntry) -> None:
        grouped.setdefault((kind, group_key), []).append(entry)

    def _is_discovered(name: str, py_name: str | None) -> bool:
        return name in discovered_set or bool(py_name and py_name in discovered_set)

    def _is_in_draft(name: str, py_name: str | None) -> bool:
        return name in draft_names or bool(py_name and py_name in draft_names)

    def _resolve_programmatic_group(
        *,
        name: str,
        py_name: str | None,
        source: str,
        is_mcp_hint: bool,
    ) -> tuple[GroupKind, str]:
        p_state = (
            plugin_by_name.get(source)
            or (tool_to_plugin.get(py_name) if py_name else None)
            or tool_to_plugin.get(name)
        )
        if p_state is not None:
            return ("plugin", p_state.plugin_name)
        kind = _classify_programmatic_source(
            source,
            is_mcp_hint=is_mcp_hint,
            cache_by_server=cache_by_server,
        )
        return (kind, source)

    seen_entry_names: set[str] = set()
    surface_tokens = 0
    searchable_tokens = 0
    code_tool: str | None = None

    if listing is not None:
        surface_tokens = listing.model_tokens
        searchable_tokens = listing.deferred_tokens
        if listing.ptc is not None:
            code_tool = listing.ptc.tool_name
        elif surface is not None and surface.programmatic is not None:
            code_tool = surface.programmatic.tool_name

        for s in listing.model:
            st = surface_by_name.get(s.name)
            ctx_tok = (
                s.context_tokens
                if s.context_tokens is not None
                else (st.context_tokens if st else 0)
            )
            entry = ToolEntry(
                tier="sent",
                name=s.name,
                python_name=None,
                source=s.source or s.group or "sent",
                description=(s.description or "").strip(),
                stub=_summary_sent_stub(s, st),
                stub_tokens=0,
                context_tokens=ctx_tok,
                seen=False,
                deferred=False,
                discovered=False,
                in_draft=False,
                enabled=True,
                direct_reason=(s.direct_reason or (st.direct_reason if st else "") or ""),
                call_count=s.call_count,
            )
            _add("sent", "sent", entry)
            seen_entry_names.add(s.name)

        for s in (*listing.deferred, *listing.upfront):
            py_name = s.python_name or s.name
            st = surface_by_py.get(py_name) or surface_by_name.get(s.name)
            is_deferred = st.deferred if st is not None else s.deferred
            tier: Tier = "searchable" if is_deferred else "callable"
            raw_source = (
                (st.source if st and st.source else None) or s.source or s.group or LOCAL_SOURCE
            )
            kind, g_key = _resolve_programmatic_group(
                name=s.name,
                py_name=py_name,
                source=raw_source,
                is_mcp_hint=s.is_mcp,
            )
            stub_txt = (
                (st.stub if st and st.stub else None)
                or (st.signature if st and st.signature else None)
                or s.signature
                or s.template
                or s.name
            )
            stub_tok = st.stub_tokens if st is not None else s.stub_tokens
            ctx_tok = st.context_tokens if st is not None else (s.context_tokens or 0)
            entry = ToolEntry(
                tier=tier,
                name=s.name,
                python_name=py_name,
                source=g_key,
                description=(s.description or (st.tool.description if st else "") or "").strip(),
                stub=stub_txt,
                stub_tokens=stub_tok,
                context_tokens=ctx_tok,
                seen=st.seen if st is not None else s.seen,
                changed=st.changed if st is not None else s.changed,
                deferred=is_deferred,
                late=st.late if st is not None else s.late,
                call_count=s.call_count,
                discovered=_is_discovered(s.name, py_name),
                in_draft=_is_in_draft(s.name, py_name),
                enabled=True,
            )
            _add(kind, g_key, entry)
            seen_entry_names.add(s.name)
            seen_entry_names.add(py_name)

        for p in listing.provider:
            if isinstance(p, ProviderToolSummary):
                st_lbl = provider_tool_status_label(p)
                entry = ToolEntry(
                    tier="provider",
                    name=p.name,
                    python_name=None,
                    source="provider",
                    description=(p.description or "").strip(),
                    stub=f"{p.name} ({p.suffix}, {st_lbl})",
                    stub_tokens=0,
                    context_tokens=0,
                    seen=False,
                    deferred=False,
                    discovered=False,
                    in_draft=False,
                    enabled=p.enabled is not False,
                    provider_status=st_lbl,
                )
                _add("provider", "provider", entry)
                seen_entry_names.add(p.name)

    elif surface is not None:
        code_tool = surface.programmatic.tool_name if surface.programmatic is not None else None
        model_tools = surface.exposed(ToolExposure.MODEL)
        surface_tokens = sum(st.context_tokens for st in model_tools)
        prog_tools = surface.programmatic_functions()
        searchable_tokens = sum(st.stub_tokens for st in prog_tools if st.deferred)

        for st in model_tools:
            entry = ToolEntry(
                tier="sent",
                name=st.tool.name,
                python_name=None,
                source=st.source or "sent",
                description=(st.tool.description or "").strip(),
                stub=st.stub or st.signature or st.tool.name,
                stub_tokens=0,
                context_tokens=st.context_tokens,
                seen=False,
                deferred=False,
                discovered=False,
                in_draft=False,
                enabled=True,
                direct_reason=st.direct_reason or "",
            )
            _add("sent", "sent", entry)
            seen_entry_names.add(st.tool.name)

        # Deferred first, matching tool_picker_items ordering
        ordered_prog = sorted(
            prog_tools,
            key=lambda item: (not item.deferred, (item.source or LOCAL_SOURCE).casefold()),
        )
        for st in ordered_prog:
            py_name = st.python_name or st.tool.name
            tier = "searchable" if st.deferred else "callable"
            raw_source = st.source or LOCAL_SOURCE
            kind, g_key = _resolve_programmatic_group(
                name=st.tool.name,
                py_name=py_name,
                source=raw_source,
                is_mcp_hint=False,
            )
            entry = ToolEntry(
                tier=tier,
                name=st.tool.name,
                python_name=py_name,
                source=g_key,
                description=(st.tool.description or "").strip(),
                stub=st.stub or st.signature or st.tool.name,
                stub_tokens=st.stub_tokens,
                context_tokens=st.context_tokens,
                seen=st.seen,
                changed=st.changed,
                deferred=st.deferred,
                late=st.late,
                discovered=_is_discovered(st.tool.name, py_name),
                in_draft=_is_in_draft(st.tool.name, py_name),
                enabled=True,
            )
            _add(kind, g_key, entry)
            seen_entry_names.add(st.tool.name)
            seen_entry_names.add(py_name)

    # Ensure every plugin in plugin_states appears, including disabled plugins whose tools
    # are absent from the active surface.
    for p_state in plugin_states:
        bucket = grouped.setdefault(("plugin", p_state.plugin_name), [])
        existing_in_bucket = {e.name for e in bucket} | {
            e.python_name for e in bucket if e.python_name
        }
        if not p_state.enabled:
            for t_name in p_state.tool_names:
                if t_name in existing_in_bucket:
                    continue
                bucket.append(
                    ToolEntry(
                        tier="searchable",
                        name=t_name,
                        python_name=t_name,
                        source=p_state.plugin_name,
                        description="",
                        stub=f"# {t_name} (plugin `{p_state.plugin_name}` tools are off)",
                        stub_tokens=0,
                        context_tokens=0,
                        seen=False,
                        deferred=True,
                        discovered=False,
                        in_draft=False,
                        enabled=False,
                    )
                )

    ordered_groups: list[ToolGroup] = []
    for (kind, g_key), entries in sorted(
        grouped.items(),
        key=lambda item: _KIND_ORDER[item[0][0]],
    ):
        ordered_groups.append(
            ToolGroup(
                key=g_key,
                kind=kind,
                entries=tuple(entries),
                cache=cache_by_server.get(g_key) if kind == "mcp" else None,
                plugin=plugin_by_name.get(g_key) if kind == "plugin" else None,
            )
        )

    return ToolCapabilityModel(
        groups=tuple(ordered_groups),
        surface_tokens=surface_tokens,
        searchable_tokens=searchable_tokens,
        code_tool=code_tool,
    )


def _format_ast_arg(arg: ast.arg, default: ast.expr | None) -> str:
    piece = arg.arg
    if arg.annotation is not None:
        piece = f"{piece}: {ast.unparse(arg.annotation)}"
    if default is not None:
        piece = f"{piece} = {ast.unparse(default)}"
    return piece


def format_stub_for_width(stub: str, width: int = 72) -> str:
    """Reflow an ``async def`` / ``def`` signature onto one parameter per line when wider than ``width``.

    Preserves the function body (including docstrings) verbatim. Falls back to ``stub`` unchanged
    when ``stub`` is not valid Python function syntax or already fits within ``width``.
    """
    if not stub or width <= 0:
        return stub
    try:
        tree = ast.parse(stub)
    except SyntaxError:
        return stub
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return stub

    fn = tree.body[0]
    lines = stub.splitlines()
    start_idx = fn.lineno - 1
    body_start_idx = (fn.body[0].lineno - 1) if fn.body else len(lines)

    if fn.body and fn.body[0].lineno == fn.lineno:
        # Single-line definition such as `async def foo(a: int, b: str) -> None: ...`
        sig_lines = [lines[start_idx]]
    else:
        sig_lines = lines[start_idx:body_start_idx]

    if all(len(ln) <= width for ln in sig_lines):
        return stub

    args = fn.args
    params: list[str] = []

    positional = [*args.posonlyargs, *args.args]
    pos_defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults)) + list(
        args.defaults
    )
    for idx, arg in enumerate(args.posonlyargs):
        params.append(_format_ast_arg(arg, pos_defaults[idx]))
    if args.posonlyargs:
        params.append("/")
    offset = len(args.posonlyargs)
    for idx, arg in enumerate(args.args):
        params.append(_format_ast_arg(arg, pos_defaults[offset + idx]))

    if args.vararg is not None:
        var_txt = f"*{args.vararg.arg}"
        if args.vararg.annotation is not None:
            var_txt = f"{var_txt}: {ast.unparse(args.vararg.annotation)}"
        params.append(var_txt)
    elif args.kwonlyargs:
        params.append("*")

    for arg, kw_def in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        params.append(_format_ast_arg(arg, kw_def))

    if args.kwarg is not None:
        kw_txt = f"**{args.kwarg.arg}"
        if args.kwarg.annotation is not None:
            kw_txt = f"{kw_txt}: {ast.unparse(args.kwarg.annotation)}"
        params.append(kw_txt)

    prefix = "async def" if isinstance(fn, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(fn.returns)}" if fn.returns is not None else ""

    rebuilt: list[str] = list(lines[:start_idx])
    if params:
        rebuilt.append(f"{prefix} {fn.name}(")
        for param in params:
            rebuilt.append(f"    {param},")
        rebuilt.append(f"){ret}:")
    else:
        rebuilt.append(f"{prefix} {fn.name}(){ret}:")

    if fn.body:
        if fn.body[0].lineno == fn.lineno:
            body_text = lines[start_idx][fn.body[0].col_offset :].strip()
            if body_text:
                rebuilt.append(f"    {body_text}")
            if start_idx + 1 < len(lines):
                rebuilt.extend(lines[start_idx + 1 :])
        else:
            rebuilt.extend(lines[body_start_idx:])

    return "\n".join(rebuilt)


__all__ = [
    "GroupKind",
    "Tier",
    "ToolCapabilityModel",
    "ToolEntry",
    "ToolGroup",
    "ToolStagingResult",
    "build_tool_capability_model",
    "format_stub_for_width",
]
