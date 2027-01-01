"""``search_tools``: find deferred sandbox functions and return their definitions.

Retrieval is deterministic lexical search: identifier-aware Unicode tokens, light plural folding
and field-weighted BM25 (BM25F), with verbatim names ranked first, then case-insensitive and
identifier matches. Documents are built once per catalogue. Results are the same canonical stubs
the ``exec_sandbox`` description and ``^tool:`` mentions use, sized to fit the result the model
sees and never cut partway through. A query naming a function that has gone says so first.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from fast_agent.mcp.common import get_resource_name, is_namespaced_name
from fast_agent.ptc.catalog import unavailable_tool_message
from fast_agent.ptc.stubs import tool_ptc_options

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from mcp_types import Tool

    from fast_agent.ptc.catalog import PtcCatalog
    from fast_agent.ptc.stubs import PtcFunction

SEARCH_FUNCTION_NAME: Final = "search_tools"
SEARCH_STUBS: Final = '''\
async def search_tools(
    *,
    query: str | None = None,
    server: str | None = None,
    limit: int = 5,
    exclude: list[str] | tuple[str, ...] | set[str] | None = None,
    offset: int = 0,
) -> str:
    """Search deferred sandbox functions by task keywords (e.g. "list repository files") or exact function name.
    Pass `server` only when certain which source from <fastagent:tool-sources> owns the capability (omit `server` to search all sources), or `exclude` to skip function names already seen.
    Without `query`, list sources or, with `server`, that source's signatures.
    Print or return results. For more, repeat with the supplied `offset`; search an exact name for details."""
    ...
'''
DEFAULT_LIMIT: Final = 5
MAX_LIMIT: Final = 20
# Budgets are UTF-8 bytes, like the limit on what the model sees of an exec_sandbox result.
_SEARCH_RESULT_BYTE_LIMIT = 13_000
"""The whole search result, unless the model's result limit is smaller."""
_RESULT_FRAMING_BYTES = 512
"""Room left for exec_sandbox's own framing (status header, ``Output:``) around the text."""
_FULL_STUBS_BYTE_BUDGET = 8000
"""Full definitions after the top match stop here; further matches are compact signatures."""
_CELL_SEARCH_BYTE_BUDGET = 20_000
"""Shared byte budget across all ``search_tools`` calls in one ``exec_sandbox`` cell."""
_COMPACT_FALLBACK_BYTE_BUDGET = 1_000
"""Room kept for compact 1-line signatures and a refinement hint once the cell budget is reached."""
_TOP_STUB_BYTE_LIMIT = 12_000
"""The top match is shown in full up to this size; larger definitions lose their docstring."""
_K1 = 1.2
_B = 0.75
_PRIMARY_WEIGHT = 3.5
_PARAMETER_WEIGHT = 2.0
_SECONDARY_WEIGHT = 1.0
# Verbatim Python or tool names outrank case-insensitive ones, which outrank exact names
# without the server prefix, which outrank identifier matches, which outrank prose.
_VERBATIM_NAME_BOOST = 4_000.0
_EXACT_NAME_BOOST = 2_000.0
_LOCAL_NAME_BOOST = 1_000.0
_NAME_MATCH_BOOST = 100.0
STOP_WORDS: Final = frozenset(
    {"a", "an", "the", "to", "for", "in", "of", "on", "and", "with", "get", "use", "run", "tool"}
)
# Han and kana are written without spaces, so each character is a token.
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_WORD = re.compile(rf"[{_CJK}]|[^\W\d_{_CJK}]+|\d+")
_ASCII_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+")
_COMPACT_HEADING = "\n# Additional matches (search exact name for full stub):"
_CELL_BUDGET_COMPACT_HEADING = (
    "\n# Additional matches (cell search budget reached; refine the query or call "
    'search_tools(query="<exact_name>") for full stubs):'
)


@dataclass(slots=True)
class CellSearchState:
    """Per-cell state shared across ``search_tools`` calls in one ``exec_sandbox`` run."""

    seen_full: set[str] = field(default_factory=set)
    bytes_used: int = 0
    cell_budget: int = _CELL_SEARCH_BYTE_BUDGET


def tokenize(text: str) -> list[str]:
    """Split text and identifiers (snake_case, camelCase, kebab-case) into folded stems.

    Words are runs of Unicode letters; ASCII words are also split at camelCase boundaries.
    """
    return [
        stem(part.casefold())
        for word in _WORD.findall(text)
        for part in (_ASCII_PART.findall(word) if word.isascii() and word.isalpha() else [word])
    ]


def stem(token: str) -> str:
    """Fold singular and plural to one stem: ``repositories`` and ``repository`` -> ``repositori``.

    Drop a plural ``s``, then a final ``e`` (``caches``/``cache`` -> ``cach``), then turn a final
    ``y`` into ``i`` (``queries``/``query`` -> ``queri``). Words ending ``ss``, ``us`` or ``is``
    are singular (``process``, ``status``, ``analysis``).
    """
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    if len(token) > 3 and token.endswith("e"):
        token = token[:-1]
    if len(token) > 2 and token.endswith("y"):
        token = token[:-1] + "i"
    return token


def _identifier(text: str) -> str:
    return re.sub(r"[\W_]+", "_", text.casefold()).strip("_")


@dataclass(frozen=True, slots=True)
class SearchDocument:
    """A function's searchable text, built once per catalogue (``PtcCatalog.search_index``)."""

    function: PtcFunction
    source: str
    names: frozenset[str]
    """Exact names, case-folded: the Python name and the tool name."""
    local_name: str
    """The case-folded tool name without its server prefix."""
    name_tokens: frozenset[str]
    fields: tuple[tuple[float, tuple[str, ...]], ...]
    """(weight, tokens) for the primary, parameter and secondary fields."""


def _document(function: PtcFunction, tool: Tool, source: str) -> SearchDocument:
    local_name = (
        get_resource_name(function.tool_name)
        if is_namespaced_name(function.tool_name)
        else function.tool_name
    )
    titles = [tool.title or ""]
    if tool.annotations is not None and tool.annotations.title:
        titles.append(tool.annotations.title)
    primary = tokenize(" ".join([function.python_name, function.tool_name, *titles, source]))
    parameters: list[str] = []
    secondary = tokenize(function.description)
    schema = _input_schema(tool)
    properties = schema.get("properties")
    for name, property_schema in properties.items() if isinstance(properties, dict) else []:
        parameters.extend(tokenize(str(name)))
        if isinstance(property_schema, dict):
            values = property_schema.get("enum")
            if isinstance(values, list):
                parameters.extend(tokenize(" ".join(str(value) for value in values)))
            description = property_schema.get("description")
            if isinstance(description, str):
                secondary.extend(tokenize(description))
    return SearchDocument(
        function=function,
        source=source,
        names=frozenset({function.python_name.casefold(), function.tool_name.casefold()}),
        local_name=local_name.casefold(),
        name_tokens=frozenset(tokenize(f"{function.python_name} {local_name}")),
        fields=(
            (_PRIMARY_WEIGHT, tuple(primary)),
            (_PARAMETER_WEIGHT, tuple(parameters)),
            (_SECONDARY_WEIGHT, tuple(secondary)),
        ),
    )


def _input_schema(tool: Tool) -> Mapping[str, Any]:
    ptc_schema = tool_ptc_options(tool).get("input_schema")
    return ptc_schema if isinstance(ptc_schema, dict) else tool.input_schema


def _documents(catalog: PtcCatalog) -> dict[str, SearchDocument]:
    """Every function's document, tokenized on the catalogue's first search and then reused."""
    index = catalog.search_index
    if not index:
        index.update(
            (name, _document(function, catalog.tools[function.tool_name], catalog.sources[name]))
            for name, function in catalog.functions.items()
        )
    return index


@dataclass(frozen=True, slots=True)
class _Match:
    document: SearchDocument
    score: float
    primary_hits: int


@dataclass(frozen=True, slots=True)
class _Query:
    verbatim: str
    folded: str
    identifier: str
    meaningful: tuple[str, ...]

    def name_boost(self, document: SearchDocument) -> float:
        function = document.function
        if self.verbatim in (function.python_name, function.tool_name):
            return _VERBATIM_NAME_BOOST
        if self.folded in document.names:
            return _EXACT_NAME_BOOST
        if self.folded == document.local_name:
            return _LOCAL_NAME_BOOST
        if (self.identifier and any(self.identifier in name for name in document.names)) or (
            self.meaningful and all(term in document.name_tokens for term in self.meaningful)
        ):
            return _NAME_MATCH_BOOST
        return 0.0


def rank(
    documents: list[SearchDocument], query: str, *, exact_only: Iterable[SearchDocument] = ()
) -> list[_Match]:
    """Rank ``documents`` for ``query``; ``exact_only`` documents match only by exact name."""
    terms = list(dict.fromkeys(tokenize(query)))
    meaningful = tuple(term for term in terms if term not in STOP_WORDS)
    wanted = _Query(query.strip(), query.strip().casefold(), _identifier(query), meaningful)
    exact = [
        _Match(document, boost, 0)
        for document in exact_only
        if (boost := wanted.name_boost(document)) >= _EXACT_NAME_BOOST
    ]
    count = len(documents)
    averages = [
        max(sum(len(d.fields[i][1]) for d in documents) / count, 1.0) if count else 1.0
        for i in range(3)
    ]
    frequency = {
        term: sum(1 for d in documents if any(term in tokens for _, tokens in d.fields))
        for term in terms
    }
    strong: list[_Match] = []
    weak: list[_Match] = []
    for document in documents:
        score = 0.0
        primary_hits = 0
        meaningful_hit = filler_name_hit = False
        for term in terms:
            weighted = 0.0
            for index, (weight, tokens) in enumerate(document.fields):
                hits = tokens.count(term)
                if not hits:
                    continue
                if term not in STOP_WORDS:
                    meaningful_hit = True
                elif index < 2:
                    filler_name_hit = True
                if index == 0:
                    primary_hits += hits
                norm = 1 - _B + _B * len(tokens) / averages[index]
                weighted += weight * hits / norm
            if weighted:
                idf = math.log(1 + (count - frequency[term] + 0.5) / (frequency[term] + 0.5))
                score += idf * weighted / (_K1 + weighted)
        # A name can match without any token in common, e.g. ``listrepositoryfiles``.
        boost = wanted.name_boost(document)
        if score <= 0 and not boost:
            continue
        match = _Match(document, score + boost, primary_hits)
        # Filler words ("get", "the", ...) count only when no content word matches anything,
        # and then only in names and parameters, never in prose.
        if meaningful_hit or boost or (not meaningful and filler_name_hit):
            strong.append(match)
        elif filler_name_hit:
            weak.append(match)
    ranked = sorted(
        [*exact, *(strong or weak)],
        key=lambda m: (
            -m.score,
            -m.primary_hits,
            m.document.function.python_name.casefold(),
            m.document.function.python_name,
        ),
    )
    # Reward partial function-name matches, not repeated words or the server prefix.
    # Keep the shortlist fixed across requested limits so expanding a search preserves order.
    shortlist = ranked[:DEFAULT_LIMIT]
    for i, match in enumerate(shortlist):
        doc = match.document
        hits = doc.name_tokens.intersection(meaningful).difference(tokenize(doc.source))
        if hits:
            shortlist[i] = replace(match, score=match.score + len(hits))
    ranked[:DEFAULT_LIMIT] = sorted(shortlist, key=lambda match: match.score, reverse=True)
    return ranked


def _excluded_names(
    exclude: list[str] | tuple[str, ...] | set[str] | frozenset[str] | None,
) -> frozenset[str]:
    if exclude is None:
        return frozenset()
    if isinstance(exclude, str | bytes) or not isinstance(exclude, list | tuple | set | frozenset):
        raise TypeError("search_tools() exclude must be a list, tuple or set of str, or None")
    names: set[str] = set()
    for item in exclude:
        if not isinstance(item, str):
            raise TypeError("search_tools() exclude items must be str")
        stripped = item.strip()
        if stripped:
            names.add(stripped)
    return frozenset(names)


def _is_excluded(function: PtcFunction, excluded: frozenset[str]) -> bool:
    if not excluded:
        return False
    local_name = (
        get_resource_name(function.tool_name)
        if is_namespaced_name(function.tool_name)
        else function.tool_name
    )
    return (
        function.python_name in excluded or function.tool_name in excluded or local_name in excluded
    )


@dataclass(frozen=True, slots=True)
class ToolSearchSourceResult:
    source: str
    returned: int
    total: int
    top_match: str

    @property
    def status(self) -> str:
        total = _count(self.total, "match", "matches")
        return total if self.returned == self.total else f"{self.returned} of {total}"


@dataclass(frozen=True, slots=True)
class ToolSearchResult:
    """Model-facing search text and the equivalent compact display information."""

    text: str
    status: str
    top_match: str | None = None
    already_shown: int = 0
    sources: tuple[ToolSearchSourceResult, ...] = ()


def search_tools(
    catalog: PtcCatalog,
    *,
    query: str | None = None,
    server: str | None = None,
    limit: int = DEFAULT_LIMIT,
    exclude: list[str] | tuple[str, ...] | set[str] | frozenset[str] | None = None,
    offset: int = 0,
    byte_limit: int | None = None,
    cell_state: CellSearchState | None = None,
) -> str:
    """Return the callable definitions as text."""
    return run_tool_search(
        catalog,
        query=query,
        server=server,
        limit=limit,
        exclude=exclude,
        offset=offset,
        byte_limit=byte_limit,
        cell_state=cell_state,
    ).text


def run_tool_search(
    catalog: PtcCatalog,
    *,
    query: str | None = None,
    server: str | None = None,
    limit: int = DEFAULT_LIMIT,
    exclude: list[str] | tuple[str, ...] | set[str] | frozenset[str] | None = None,
    offset: int = 0,
    byte_limit: int | None = None,
    cell_state: CellSearchState | None = None,
) -> ToolSearchResult:
    """Search the catalog, returning model-facing text and display information.

    ``byte_limit`` is how much of an ``exec_sandbox`` result the model sees; the text returned
    fits inside it with room for the result's framing. When ``cell_state`` is provided, sibling
    calls in the same ``exec_sandbox`` run share a byte budget and skip repeating full stubs
    already emitted earlier in that run.
    """
    if query is not None and not isinstance(query, str):
        raise TypeError("search_tools() query must be a str or None")
    if server is not None and not isinstance(server, str):
        raise TypeError("search_tools() server must be a str or None")
    if isinstance(limit, bool) or not isinstance(limit, int):
        raise TypeError("search_tools() limit must be an int")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError("search_tools() offset must be a non-negative integer")
    excluded = _excluded_names(exclude)
    limit = min(max(limit, 1), MAX_LIMIT)
    budget = _SEARCH_RESULT_BYTE_LIMIT
    max_result_budget: int | None = None
    if byte_limit is not None:
        framing = min(_RESULT_FRAMING_BYTES, byte_limit // 2)
        max_result_budget = max(0, byte_limit - framing)
        budget = min(budget, max_result_budget)
    remaining_cell: int | None = None
    cell_budget_active = False
    if cell_state is not None:
        cell_cap = (
            min(cell_state.cell_budget, max_result_budget)
            if max_result_budget is not None
            else cell_state.cell_budget
        )
        remaining_cell = max(0, cell_cap - cell_state.bytes_used)
        if cell_state.bytes_used > 0:
            cell_budget_active = True
            budget = min(budget, max(remaining_cell, _COMPACT_FALLBACK_BYTE_BUDGET))
        else:
            budget = min(budget, remaining_cell)
    seen_full = cell_state.seen_full if cell_state is not None and offset == 0 else None
    newly_shown_full: list[str] = []
    result = _search_result(
        catalog,
        query,
        server,
        limit,
        excluded,
        budget,
        seen_full=seen_full,
        remaining_cell=remaining_cell if cell_budget_active else None,
        newly_shown_full=newly_shown_full,
    )
    page = _result_page(result.text, offset, budget)
    if cell_state is not None:
        if offset == 0:
            cell_state.seen_full.update(newly_shown_full)
        cell_state.bytes_used += _size(page)
    if offset:
        return ToolSearchResult(
            page, f"result page · offset {offset}" if page else "no more results"
        )
    if page != result.text:
        return ToolSearchResult(page, "partial results")
    return result


def _result_page(result: str, offset: int, budget: int) -> str:
    """Fit the returned text and its continuation in the budget, preferring whole lines."""
    remaining = result[offset:]
    encoded = remaining.encode()
    if len(encoded) <= budget:
        return remaining
    continuation = "\n# Continue with offset={}"
    room = budget - len(continuation.format(len(result)))
    if room < 4:  # Insufficient room for one UTF-8 character and a continuation.
        return "Result limit too small."[:budget]
    prefix = encoded[:room].decode(errors="ignore")
    end = prefix.rfind("\n") + 1 or len(prefix)
    return prefix[:end] + continuation.format(offset + end)


def _search_result(
    catalog: PtcCatalog,
    query: str | None,
    server: str | None,
    limit: int,
    excluded: frozenset[str],
    budget: int,
    *,
    seen_full: set[str] | None = None,
    remaining_cell: int | None = None,
    newly_shown_full: list[str] | None = None,
) -> ToolSearchResult:
    source = None
    if server is not None and server.strip():
        source = _resolve_source(catalog, server)
        if source is None:
            return ToolSearchResult(_unknown_source(catalog, server), "unknown server")
        entry = catalog.roster.find(source)
        if entry is not None and entry.functions == 0:
            note = f" ({entry.note})" if entry.note else ""
            return ToolSearchResult(
                f"# search_tools: source `{source}` has no searchable functions{note}.",
                "no searchable functions",
            )
    if query is None or not query.strip():
        if source is None:
            return _list_sources(catalog)
        functions = [
            function
            for name, function in catalog.functions.items()
            if name in catalog.deferred
            and catalog.sources[name] == source
            and not _is_excluded(function, excluded)
        ]
        return _list_source(functions, source, budget, excluded=bool(excluded))
    index = _documents(catalog)
    documents = [
        document
        for name, document in index.items()
        if name in catalog.deferred and (source is None or document.source == source)
    ]
    upfront = (
        [
            document
            for name, document in index.items()
            if name not in catalog.deferred and not _is_excluded(document.function, excluded)
        ]
        if source is None
        else []
    )
    all_matches = rank(documents, query, exact_only=upfront)
    matches = [
        match for match in all_matches if not _is_excluded(match.document.function, excluded)
    ]
    retired = _retired_name(catalog, query)
    other_hint = (
        _other_source_hint(catalog, index, query, source, excluded) if source is not None else None
    )
    if not matches:
        if retired is not None:
            return ToolSearchResult(
                f"# search_tools: {unavailable_tool_message(retired)}", "tool unavailable"
            )
        base = _no_matches(
            catalog, query, source, excluded_hits=len(all_matches) if excluded else 0
        )
        return ToolSearchResult(
            f"{other_hint}\n{base}" if other_hint else base,
            "no remaining matches" if excluded and all_matches else "no matches",
        )
    notes = [
        *([f"# Note: {unavailable_tool_message(retired)}"] if retired is not None else []),
        *([other_hint] if other_hint is not None else []),
    ]
    note = "\n".join(notes) if notes else None
    return _render_matches(
        matches,
        limit,
        source,
        budget,
        note,
        seen_full=seen_full,
        remaining_cell=remaining_cell,
        newly_shown_full=newly_shown_full,
    )


def _other_source_hint(
    catalog: PtcCatalog,
    index: dict[str, SearchDocument],
    query: str,
    source: str,
    excluded: frozenset[str],
) -> str | None:
    global_docs = [
        document
        for name, document in index.items()
        if name in catalog.deferred and not _is_excluded(document.function, excluded)
    ]
    if not global_docs:
        return None
    global_matches = rank(global_docs, query)
    best_scoped = max(
        (match.score for match in global_matches if match.document.source == source),
        default=0.0,
    )
    stronger = [
        match
        for match in global_matches
        if match.document.source != source and match.score > best_scoped
    ]
    if not stronger:
        return None
    examples = ", ".join(match.document.function.python_name for match in stronger[:3])
    if best_scoped <= 0.0:
        return (
            f"# Note: matching functions exist in other sources ({examples}); "
            "omit `server` to search all sources."
        )
    return (
        f"# Note: stronger matches exist in other sources ({examples}); "
        "omit `server` to include them."
    )


def _retired_name(catalog: PtcCatalog, query: str) -> str | None:
    """The function ``query`` names, verbatim or case-insensitively, if its tool has gone."""
    name = query.strip()
    if name in catalog.retired:
        return name
    if name in catalog.functions:
        return None
    folded = name.casefold()
    return next((old for old in sorted(catalog.retired) if old.casefold() == folded), None)


def _resolve_source(catalog: PtcCatalog, server: str) -> str | None:
    """Match ``server`` exactly, else case-insensitively or ignoring punctuation if unique."""
    sources = set(catalog.sources.values()) | {entry.name for entry in catalog.roster.entries}
    wanted = server.strip()
    if wanted in sources:
        return wanted
    for normalize in (_fold, _compact):
        matches = [name for name in sources if normalize(name) == normalize(wanted)]
        if len(matches) == 1:
            return matches[0]
    return None


def _fold(name: str) -> str:
    return name.casefold()


def _compact(name: str) -> str:
    return re.sub(r"[^0-9a-z]", "", name.casefold())


def _unknown_source(catalog: PtcCatalog, server: str) -> str:
    return (
        f"# search_tools: unknown server `{server}`.\n"
        + _source_lines(catalog)
        + "\nPass one of these names as `server`, or omit `server` to search every source."
    )


def _source_lines(catalog: PtcCatalog) -> str:
    entries = catalog.roster.entries
    if not entries:
        return "No sources have searchable functions."
    lines = ["Searchable sources:"]
    for entry in entries:
        note = f" ({entry.note})" if entry.note else ""
        lines.append(f"- {entry.name}: {_count(entry.functions, 'function')}{note}")
    return "\n".join(lines)


def _list_sources(catalog: PtcCatalog) -> ToolSearchResult:
    total = _count(sum(entry.functions for entry in catalog.roster.entries), "searchable function")
    return ToolSearchResult(
        f"# search_tools: {total}\n"
        + _source_lines(catalog)
        + '\nSearch with `await search_tools(query="operation object")` (omit `server` unless the target source is certain).',
        total,
    )


def _list_source(
    functions: list[PtcFunction], source: str, budget: int, *, excluded: bool = False
) -> ToolSearchResult:
    suffix = " (after `exclude`)" if excluded else ""
    header = f"# search_tools: {_count(len(functions), 'function')} in `{source}`{suffix}"
    footer = "# Search by exact name for a function's full definition."
    more = "# ... {} more; pass a `query` to search this source."
    room = budget - _size(header) - _size(footer) - _size(more.format(len(functions))) - 2
    lines = [header]
    skipped = 0
    for function in functions:
        line = _signature_line(function, room)
        if line is None:
            skipped += 1
            continue
        lines.append(line)
        room -= _size(line) + 1
    if skipped:
        lines.append(more.format(skipped))
    lines.append(footer)
    return ToolSearchResult("\n".join(lines), _count(len(functions), "function"))


def _signature_line(function: PtcFunction, room: int) -> str | None:
    """``function``'s one-line signature, or with its parameters collapsed, in ``room`` bytes."""
    for line in (
        f"async def {function.signature()}",
        f"async def {function.python_name}(...) -> ...",
    ):
        if _size(line) + 1 <= room:
            return line
    return None


def _no_matches(
    catalog: PtcCatalog, query: str, source: str | None, *, excluded_hits: int = 0
) -> str:
    scope = f" in `{source}`" if source else ""
    if excluded_hits:
        return (
            f"# search_tools: no remaining functions match `{query.strip()}`{scope} "
            f"({_count(excluded_hits, 'match', 'matches')} excluded)."
        )
    return (
        f"# search_tools: no functions match `{query.strip()}`{scope}. Try other task words "
        "(an operation and an object), or a broader query.\n" + _source_lines(catalog)
    )


def _render_matches(
    matches: list[_Match],
    limit: int,
    source: str | None,
    budget: int,
    note: str | None,
    *,
    seen_full: set[str] | None = None,
    remaining_cell: int | None = None,
    newly_shown_full: list[str] | None = None,
) -> ToolSearchResult:
    """Render full stubs, then compact signatures, within ``budget``; never part of a stub."""
    shown = matches[:limit]
    already_shown = (
        [
            match.document.function.python_name
            for match in shown
            if match.document.function.python_name in seen_full
        ]
        if seen_full
        else []
    )
    to_render = (
        [match for match in shown if match.document.function.python_name not in seen_full]
        if seen_full
        else shown
    )
    scope = f" (source: {source})" if source else ""
    total = _count(len(matches), "match", "matches")
    lines = [note] if note else []
    header_line = len(lines)
    lines.append(f"# search_tools: showing {len(shown)} of {total}{scope}")
    if already_shown:
        lines.append(f"# Already shown in this run: {', '.join(already_shown)}")
    # Keep room for the compact heading and the omitted-matches line.
    compact_heading_reserve = (
        max(_size(_COMPACT_HEADING), _size(_CELL_BUDGET_COMPACT_HEADING))
        if remaining_cell is not None
        else _size(_COMPACT_HEADING)
    )
    room = (
        budget
        - _size("\n".join(lines))
        - compact_heading_reserve
        - _size(_omitted_line(len(matches), raise_limit=True))
        - 2
    )
    full_room = (
        min(room, _FULL_STUBS_BYTE_BUDGET, remaining_cell)
        if remaining_cell is not None
        else min(room, _FULL_STUBS_BYTE_BUDGET)
    )
    initial_full_room_cell_capped = (
        remaining_cell is not None and min(room, remaining_cell) < _FULL_STUBS_BYTE_BUDGET
    )
    remaining_cell_left = remaining_cell
    compact: list[str] = []
    compacting = remaining_cell is not None and remaining_cell <= 0
    demoted_by_cell_budget = compacting
    available_names = set(already_shown)
    skipped = 0
    for index, match in enumerate(to_render):
        document = match.document
        block = f"\n# source: {document.source}\n{document.function.stub()}"
        if index == 0 and remaining_cell is None:
            block = _top_block(document, block, room)
        elif compacting or _size(block) + 1 > full_room:
            # Once one definition does not fit, the rest keep rank order as signatures.
            if remaining_cell_left is not None and (
                remaining_cell_left <= 0
                or _size(block) + 1 > remaining_cell_left
                or initial_full_room_cell_capped
            ):
                demoted_by_cell_budget = True
            compacting = True
            line = _signature_line(document.function, room)
            if line is None:
                skipped += 1
            else:
                compact.append(line)
                available_names.add(document.function.python_name)
                room -= _size(line) + 1
            continue
        lines.append(block)
        available_names.add(document.function.python_name)
        if newly_shown_full is not None:
            newly_shown_full.append(document.function.python_name)
        block_size = _size(block) + 1
        room -= block_size
        full_room -= block_size
        if remaining_cell_left is not None:
            remaining_cell_left -= block_size
    if compact:
        lines.append(_CELL_BUDGET_COMPACT_HEADING if demoted_by_cell_budget else _COMPACT_HEADING)
        lines.extend(compact)
    omitted = len(matches) - len(shown) + skipped
    if omitted:
        lines.append(_omitted_line(omitted, raise_limit=not skipped and limit < MAX_LIMIT))
    returned = len(matches) - omitted
    lines[header_line] = f"# search_tools: showing {returned} of {total}{scope}"
    totals = Counter(match.document.source for match in matches)
    first_by_source: dict[str, str] = {}
    returned_by_source: Counter[str] = Counter()
    for match in shown:
        document = match.document
        name = document.function.python_name
        if name in available_names:
            first_by_source.setdefault(document.source, name)
            returned_by_source[document.source] += 1
    sources = tuple(
        ToolSearchSourceResult(source, returned_by_source[source], totals[source], top_match)
        for source, top_match in first_by_source.items()
    )
    status = f"{returned} of {total}" if omitted else total
    return ToolSearchResult(
        "\n".join(lines),
        status,
        sources[0].top_match if sources else None,
        len(already_shown),
        sources,
    )


def _top_block(document: SearchDocument, block: str, room: int) -> str:
    """The top match in full if it fits, else without its docstring or, at worst, parameters."""
    if _size(block) + 1 <= min(room, _TOP_STUB_BYTE_LIMIT):
        return block
    function = document.function
    source = f"\n# source: {document.source}\n"
    without_docstring = (
        f"{source}async def {function.signature()}:\n"
        f"    # Docstring omitted: the definition is {_size(block)} bytes.\n    ..."
    )
    if _size(without_docstring) + 1 <= room:
        return without_docstring
    return (
        f"{source}async def {function.python_name}(...) -> ...:\n"
        f"    # Parameters omitted: the definition is {_size(block)} bytes, over the result limit.\n"
        "    ..."
    )


def _omitted_line(count: int, *, raise_limit: bool) -> str:
    advice = "raise `limit` or refine the query" if raise_limit else "refine the query"
    return f"\n# {_count(count, 'more match', 'more matches')}: {advice}."


def _count(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else plural or singular + 's'}"


def _size(text: str) -> int:
    return len(text.encode())
