"""The PTC function catalogue: stable names, sources and definition visibility.

``ProgrammaticToolRuntime`` rebuilds a ``PtcCatalog`` whenever the agent's tools are listed.
Each sandbox run captures one catalogue, so a tool list refresh (``/mcp connect``, a
``tools/list_changed`` notification) never changes the functions a running program sees.
``PtcNameLedger`` keeps every Python name assigned during a conversation bound to the same tool,
so a newly connected tool can neither take an existing name nor inherit a removed tool's name.
"""

from __future__ import annotations

import hashlib
import keyword
from dataclasses import dataclass, field
from functools import cached_property
from typing import TYPE_CHECKING, Final, Literal

from fast_agent.mcp.common import McpDestination, get_server_name, is_namespaced_name
from fast_agent.ptc.vocabulary import is_builtin_tool
from fast_agent.tools.filesystem_tool_definitions import (
    ATTACH_MEDIA_TOOL_NAME,
    WRITE_TEXT_FILE_TOOL_NAME,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mcp_types import Tool

    from fast_agent.ptc.search import SearchDocument
    from fast_agent.ptc.stubs import PtcFunction

PtcToolFormat = Literal["json", "freeform"]

MAX_HELPER_NAMES: Final = 256
PTC_SEARCH_EXTRA_THRESHOLD: Final = 3
"""Legacy extra-function count threshold (superseded by PTC_SEARCH_EXTRA_BYTE_THRESHOLD)."""
PTC_SEARCH_EXTRA_BYTE_THRESHOLD: Final = 32_768
"""Tool search starts deferring definitions when extra function stubs exceed this byte budget (~30 typical tools)."""
BUILTIN_SOURCE: Final = "builtin"
LOCAL_SOURCE: Final = "local"
CARD_SOURCE: Final = "card"
AGENTS_SOURCE: Final = "agents"
TOOL_SOURCES_TAG: Final = "fastagent:tool-sources"
TOOL_SOURCES_FINGERPRINT_META: Final = "fast_agent_tool_sources_fingerprint"
"""Text block metadata recording which source roster a user message carried."""
_MAX_ROSTER_ENTRIES = 40
_ROSTER_HEADER = (
    "Searchable tool sources in `exec_sandbox` (discover signatures across all sources with "
    '`await search_tools(query="...")`; pass `server="..."` only when the source is known):'
)


@dataclass(frozen=True, slots=True)
class ToolRoute:
    """A tool's origin and raw name (server-qualified for MCP), independent of any alias.

    ``name`` is the listed (possibly truncated) name; an MCP tool discovered by the agent is
    identified by its full ``destination``, so a different tool sharing that name is a
    different route.
    """

    origin: Literal["builtin", "local", "mcp"]
    name: str
    destination: McpDestination | None = None

    @classmethod
    def from_tool(cls, tool: Tool) -> ToolRoute:
        """Default origin for standalone runtimes that receive tools without agent aliases."""
        if is_builtin_tool(tool):
            return cls("builtin", tool.name)
        return cls("mcp" if is_namespaced_name(tool.name) else "local", tool.name)


@dataclass(frozen=True, slots=True)
class PtcBindings:
    """The conversation's name reservations, including tools currently unavailable."""

    functions: dict[str, ToolRoute]
    listed: dict[str, ToolRoute]
    # Reservations only, never a source of callable definitions.
    helper_names: tuple[str, ...] = ()


def unavailable_tool_message(name: str) -> str:
    return f"`{name}` is no longer available (its tool source was disconnected or removed)."


def function_source(tool: Tool, overrides: Mapping[str, str], route: ToolRoute | None) -> str:
    """The source group a function is listed and searched under.

    ``route`` is the tool's origin; without one, the origin is inferred from the tool.
    """
    route = route or ToolRoute.from_tool(tool)
    if route.origin == "builtin":
        return BUILTIN_SOURCE
    override = overrides.get(tool.name)
    if override is not None:
        return override
    if route.origin == "mcp":
        if route.destination is not None:
            return route.destination.server_name
        return get_server_name(route.name)
    return LOCAL_SOURCE


class PtcNameLedger:
    """Python names assigned to tools during one conversation.

    A name stays bound to its tool's identity after the tool disappears, so the name is never
    reassigned: old code (or old definitions in history) cannot reach a different tool.
    """

    def __init__(self) -> None:
        self._names: dict[ToolRoute, str] = {}
        self._identities: dict[str, ToolRoute] = {}
        self.listed: dict[str, ToolRoute] = {}
        self.helper_names: set[str] = set()

    def allocate(
        self,
        identity: ToolRoute,
        candidate: str,
        taken: Collection[str],
        reserved: Collection[str] = (),
    ) -> str:
        """Return ``identity``'s name, assigning ``candidate`` or a free variant on first use.

        ``taken`` holds names already used in the catalogue being built; ``reserved`` names
        are sandbox globals a function must not shadow (they can change between builds).
        """
        assigned = self._names.get(identity)
        if assigned is not None and assigned not in taken and assigned not in reserved:
            return assigned
        name = candidate
        suffix = 2
        while (
            name in taken
            or name in reserved
            or (name in self._identities and self._identities[name] != identity)
        ):
            name = f"{candidate}_{suffix}"
            suffix += 1
        self._names[identity] = name
        self._identities[name] = identity
        return name

    def snapshot(self) -> PtcBindings:
        return PtcBindings(
            self._identities.copy(), self.listed.copy(), tuple(sorted(self.helper_names))
        )

    def restore(self, bindings: PtcBindings) -> None:
        # Restored names enter generated Python stubs and the sandbox prelude.
        for name in bindings.functions:
            if not name.isascii() or not name.isidentifier() or keyword.iskeyword(name):
                raise ValueError(f"Invalid PTC function name: {name!r}")
        self.restore_helper_names(bindings.helper_names)
        self._identities = bindings.functions.copy()
        self._names = {route: name for name, route in bindings.functions.items()}
        self.listed = bindings.listed.copy()

    def restore_helper_names(self, names: Collection[str]) -> None:
        """Keep old calls from reaching a new tool, even if the definition is gone."""
        if (
            len(names) > MAX_HELPER_NAMES
            or len(self.helper_names.union(names)) > MAX_HELPER_NAMES
            or any(
                len(n) > 64
                or not n.isascii()
                or not n.isidentifier()
                or n.startswith("_")
                or keyword.iskeyword(n)
                for n in names
            )
        ):
            raise ValueError("Invalid PTC helper reservations")
        # The verified registry and the name-only bindings may arrive separately.
        self.helper_names.update(names)

    def assigned(self, name: str) -> bool:
        """Has this name ever been assigned to a tool in this conversation?"""
        return name in self._identities

    def retired(self, current: Collection[str]) -> frozenset[str]:
        """Names assigned earlier in the conversation that are not in ``current``."""
        return frozenset(name for name in self._identities if name not in current)

    def clear(self) -> None:
        self._names.clear()
        self._identities.clear()
        self.listed.clear()
        self.helper_names.clear()


@dataclass(frozen=True, slots=True)
class SourceEntry:
    name: str
    functions: int
    note: str | None = None
    """Why a configured source has no searchable functions, e.g. not connected."""


@dataclass(frozen=True, slots=True)
class SourceRoster:
    """Sources of searchable functions, announced to the model without listing each function."""

    entries: tuple[SourceEntry, ...] = ()

    def find(self, name: str) -> SourceEntry | None:
        folded = name.strip().casefold()
        return next((entry for entry in self.entries if entry.name.casefold() == folded), None)

    def render(self) -> str:
        lines = [
            f"<{TOOL_SOURCES_TAG}>",
            _ROSTER_HEADER,
        ]
        lines.extend(_entry_line(entry) for entry in self.entries[:_MAX_ROSTER_ENTRIES])
        omitted = len(self.entries) - _MAX_ROSTER_ENTRIES
        if omitted > 0:
            lines.append(f"- ... {omitted} more (list them with `await search_tools()`)")
        lines.append(f"</{TOOL_SOURCES_TAG}>")
        return "\n".join(lines)

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.render().encode()).hexdigest()[:16]


def _entry_line(entry: SourceEntry) -> str:
    noun = "function" if entry.functions == 1 else "functions"
    line = f"- {entry.name}: {entry.functions} {noun}"
    return f"{line} ({entry.note})" if entry.note else line


def _events_source_note(server: str) -> str:
    return f'supports events — use events(action="list", server="{server}")'


def _skills_source_note(server: str) -> str:
    return f'supports skills — see <fastagent:mcp-skills> or read_mcp_skill(server="{server}", ...)'


def _join_notes(*notes: str | None) -> str | None:
    parts = [note for note in notes if note]
    return "; ".join(parts) if parts else None


def build_roster(
    sources: Mapping[str, str],
    deferred: Collection[str],
    unavailable: Mapping[str, str],
    *,
    events_sources: Collection[str] = (),
    skills_sources: Collection[str] = (),
) -> SourceRoster:
    """Count deferred functions per source; ``unavailable`` maps empty sources to a note."""
    events_set = frozenset(events_sources)
    skills_set = frozenset(skills_sources)

    def _extension_notes(name: str) -> str | None:
        return _join_notes(
            _events_source_note(name) if name in events_set else None,
            _skills_source_note(name) if name in skills_set else None,
        )

    counts: dict[str, int] = {}
    for python_name in deferred:
        source = sources[python_name]
        counts[source] = counts.get(source, 0) + 1
    entries = [SourceEntry(name, count, _extension_notes(name)) for name, count in counts.items()]
    entries.extend(
        SourceEntry(
            name,
            0,
            _join_notes(note, _extension_notes(name)),
        )
        for name, note in unavailable.items()
        if name not in counts
    )
    seen = set(counts) | set(unavailable)
    entries.extend(
        SourceEntry(name, 0, _extension_notes(name))
        for name in (events_set | skills_set)
        if name not in seen
    )
    return SourceRoster(tuple(sorted(entries, key=lambda entry: entry.name.casefold())))


@dataclass(frozen=True)
class PtcCatalog:
    """An immutable snapshot of the sandbox's functions and their definition visibility."""

    functions: Mapping[str, PtcFunction] = field(default_factory=dict)
    """Every callable function by Python name, upfront or deferred."""
    tools: Mapping[str, Tool] = field(default_factory=dict)
    """The tool behind each function, by tool name."""
    sources: Mapping[str, str] = field(default_factory=dict)
    """Source group by Python name."""
    deferred: frozenset[str] = frozenset()
    """Python names deferred behind ``search_tools`` rather than listed in the description."""
    late: frozenset[str] = frozenset()
    """Python names added after the conversation's initial description was sent."""
    search_active: bool = False
    roster: SourceRoster = field(default_factory=SourceRoster)
    shared_functions: tuple[str, ...] = ()
    """Functions whose tools the model can also call directly."""
    shell_function: PtcFunction | None = None
    tool_format: PtcToolFormat = "json"
    literal_blocks: bool = False
    """Text framing and name reservations are frozen with the tool surface."""
    type_check_stubs: str = ""
    retired: frozenset[str] = frozenset()
    """Names assigned earlier in this conversation whose tools are gone."""
    routes: Mapping[str, ToolRoute] = field(default_factory=dict)
    """Origin-qualified destination of each canonical function's tool, by listed
    name; a run dispatches its nested calls through the routes of the catalogue it captured."""
    search_index: dict[str, SearchDocument] = field(
        default_factory=dict, init=False, compare=False, repr=False
    )
    """``search_tools`` documents by Python name, built on this catalogue's first search."""

    def builtin_function_name(self, tool_name: str) -> str | None:
        """Sandbox name of a built-in, not a same-named user tool."""
        tool = self.tools.get(tool_name)
        if tool is not None and is_builtin_tool(tool):
            for name, function in self.functions.items():
                if function.tool_name == tool.name:
                    return name
        return None

    @cached_property
    def literal_writer(self) -> str | None:
        """The built-in in the literal example is part of the cached instructions."""
        return (
            self.builtin_function_name(WRITE_TEXT_FILE_TOOL_NAME) if self.literal_blocks else None
        )

    @cached_property
    def attach_media_function(self) -> str | None:
        return self.builtin_function_name(ATTACH_MEDIA_TOOL_NAME)

    @cached_property
    def mention_names(self) -> frozenset[str]:
        """Names accepted by ``^tool:``, computed on first use of this snapshot."""
        return frozenset(self.functions) | (self.tools.keys() - self.retired)

    @property
    def upfront(self) -> list[PtcFunction]:
        excluded = self.deferred | self.late
        return [f for name, f in self.functions.items() if name not in excluded]

    @property
    def deferred_functions(self) -> list[PtcFunction]:
        return [f for name, f in self.functions.items() if name in self.deferred]

    @property
    def late_functions(self) -> list[PtcFunction]:
        return [f for name, f in self.functions.items() if name in self.late]
