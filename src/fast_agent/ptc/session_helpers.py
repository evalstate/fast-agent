"""Checked PTC session definitions, never interpreter state or execution rights.

A plan belongs to one serialized sandbox call. It overlays declarations on the
committed working copy, pins only their direct dependencies and selects a
dependency-ordered feed. Nothing is published until the caller has succeeded.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from graphlib import CycleError, TopologicalSorter
from secrets import token_hex
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fast_agent.ptc.catalog import MAX_HELPER_NAMES, ToolRoute
from fast_agent.ptc.definitions import definition_version
from fast_agent.ptc.helper_history import HelperCell, HelperRevision, HelperSummary
from fast_agent.ptc.helper_syntax import Declaration, literal_conflict, parse_cell
from fast_agent.ptc.output import SHOW_HELPER, SLICE_FILE_HELPER
from fast_agent.ptc.prompt import PREIMPORTED_MODULES, PTC_TOOL_NAME
from fast_agent.ptc.search import SEARCH_FUNCTION_NAME
from fast_agent.ptc.stubs import BASE_SANDBOX_GLOBALS, SANDBOX_MODULES

if TYPE_CHECKING:
    from pydantic_monty import AsyncMontySession

    from fast_agent.ptc.catalog import PtcCatalog, PtcNameLedger
    from fast_agent.ptc.helper_history import HelperHistory
    from fast_agent.ptc.stored_exec import StoredExec

HELPER_NAMES = frozenset({"persist", "helpers", "helper_source", "forget_helper"})
HELPER_STUBS = """\
async def helpers() -> dict[str, dict[str, Any]]: ...
async def helper_source(name: str) -> str: ...
async def forget_helper(name: str) -> bool: ...
"""
HELPERS_META = "fast_agent_ptc_helpers"
HELPER_NOTICE_META = "fast_agent_ptc_helper_notice"
_ALWAYS = BASE_SANDBOX_GLOBALS | PREIMPORTED_MODULES | (HELPER_NAMES - {"persist"})
_RESERVED = (
    _ALWAYS
    | SANDBOX_MODULES
    | HELPER_NAMES
    | SHOW_HELPER.names
    | SLICE_FILE_HELPER.names
    | {PTC_TOOL_NAME, SEARCH_FUNCTION_NAME}
)
_MAX_HELPERS = 32
_MAX_BYTES = 64 * 1024
_MAX_DEPENDENCIES = 64


def helper_trace(value: object) -> dict[str, object] | None:
    """Allow only bounded public names, revision IDs and counts from persisted metadata."""
    if not isinstance(value, dict) or value.get("version") != 1:
        return None

    def valid_name(name: object) -> bool:
        return (
            isinstance(name, str) and re.fullmatch(r"[a-zA-Z]\w{0,63}", name, re.ASCII) is not None
        )

    trace: dict[str, object] = {"version": 1}
    for key in ("available", "saved"):
        refs = value.get(key)
        if not isinstance(refs, dict) or len(refs) > _MAX_HELPERS:
            return None
        if not all(
            valid_name(name) and isinstance(pin, str) and re.fullmatch("[0-9a-f]{10}", pin)
            for name, pin in refs.items()
        ):
            return None
        trace[key] = refs
    if "entered" in value:
        counts = value["entered"]
        if counts is not None and (
            not isinstance(counts, dict)
            or len(counts) > _MAX_HELPERS
            or not all(
                name in value["available"] and type(n) is int and 0 < n < 2**63
                for name, n in counts.items()
            )
        ):
            return None
        trace["entered"] = counts
    forgotten = value.get("forgotten")
    if (
        not isinstance(forgotten, list)
        or len(forgotten) > _MAX_HELPERS
        or not all(map(valid_name, forgotten))
    ):
        return None
    return {**trace, "forgotten": forgotten}


def _digest(data: object) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Definition:
    declaration: Declaration
    pins: dict[str, str]
    revision: str

    @property
    def source(self) -> str:
        return "@persist\n" + self.declaration.source

    @property
    def ref(self) -> str:
        return f"{self.declaration.name}@{self.revision[:10]}"


@dataclass(slots=True)
class HelperEnvironment:
    catalog: PtcCatalog
    prelude: frozenset[str]
    _tools: dict[str, str] = field(default_factory=dict, init=False)

    def literal_problem(self, decl: Declaration) -> str | None:
        if self.catalog.literal_blocks:
            return literal_conflict(decl.name, decl.references)
        return None

    def reserved(self, name: str) -> bool:
        return name in _RESERVED or name in self.prelude or name in self.catalog.functions

    def pin(self, name: str) -> str | None:
        if name in self.prelude or name == SEARCH_FUNCTION_NAME and self.catalog.search_active:
            return "sandbox"
        function = self.catalog.functions.get(name)
        if function is None:
            return None
        if name not in self._tools:
            tool = self.catalog.tools[function.tool_name]
            route = self.catalog.routes.get(function.tool_name) or ToolRoute.from_tool(tool)
            self._tools[name] = "tool:" + _digest([asdict(route), definition_version(tool)])
        return self._tools[name]


def _bind(
    edits: dict[str, Declaration], definitions: dict[str, Definition], env: HelperEnvironment
) -> None:
    """Bind the whole leading block together, including forward references."""
    graph = {name: decl.references & edits.keys() for name, decl in edits.items()}
    try:
        order = list(TopologicalSorter(graph).static_order())
    except CycleError as exc:
        raise ValueError("Helper dependency cycle: " + " → ".join(exc.args[1])) from None
    for name in order:
        decl = edits[name]
        if problem := env.literal_problem(decl):
            raise ValueError(problem)
        if env.reserved(name) or name in env.catalog.retired:
            raise ValueError(f"`{name}` is reserved. Choose a different helper name.")
        pins: dict[str, str] = {}
        for dep in sorted(decl.references - _ALWAYS):
            if dep in definitions:
                pins[dep] = "helper:" + definitions[dep].revision
            elif pin := env.pin(dep):
                pins[dep] = pin
            else:
                raise ValueError(
                    f"`{name}` refers to unavailable `{dep}`. Pass it as an argument, "
                    f"or load or import it inside `{name}`. Helpers cannot capture cell variables."
                )
        if len(pins) > _MAX_DEPENDENCIES:
            raise ValueError(f"`{name}` exceeds {_MAX_DEPENDENCIES} direct dependencies.")
        definitions[name] = Definition(decl, pins, _digest([decl.source, pins]))


def _problems(definitions: dict[str, Definition], env: HelperEnvironment) -> dict[str, str]:
    """Explain unavailability without preventing unrelated cells, inspection or deletion."""
    problems: dict[str, str] = {}
    checked: set[str] = set()

    def check(name: str) -> None:
        if name in checked:
            return
        checked.add(name)
        if problem := env.literal_problem(definitions[name].declaration):
            problems[name] = "blocked: " + problem.removesuffix(".")
            return
        for dep, pin in definitions[name].pins.items():
            if pin.startswith("helper:"):
                if dep not in definitions or "helper:" + definitions[dep].revision != pin:
                    problems[name] = f"stale: `{dep}` changed or was forgotten"
                    return
                check(dep)
                if dep in problems:
                    problems[name] = f"blocked: `{dep}` is unavailable"
                    return
            elif env.pin(dep) != pin:
                problems[name] = f"blocked: `{dep}` changed or is unavailable"
                return

    for name in definitions:
        check(name)
    return problems


class _SavedDefinition(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    source: str
    pins: dict[str, str] = Field(max_length=_MAX_DEPENDENCIES)
    revision: str
    author: str | None = Field(max_length=120)
    saved_in: int = Field(gt=0)
    calls: int = Field(ge=0, lt=2**63)
    reuse_cells: int = Field(ge=0)
    calls_incomplete: bool

    def parse(self) -> Definition:
        # Re-derive the signature, scope and insertion point. Never accept caller
        # statements, source from the history index or a newly inferred binding.
        parsed = parse_cell("@persist\n" + self.source)
        if len(parsed.declarations) != 1 or parsed.declarations[0].source != self.source:
            raise ValueError("Expected exactly one helper definition")
        decl = parsed.declarations[0]
        if (
            decl.name in _RESERVED
            or self.pins.keys() != decl.references - _ALWAYS
            or self.revision != _digest([decl.source, self.pins])
            or not all(
                pin == "sandbox" or re.fullmatch(r"(helper|tool):[0-9a-f]{64}", pin)
                for pin in self.pins.values()
            )
        ):
            raise ValueError("Invalid helper bindings")
        return Definition(decl, self.pins, self.revision)


class HelperCheckpoint(BaseModel):
    """Only committed declarations and aggregate observations; no callbacks or grants."""

    model_config = ConfigDict(strict=True, extra="forbid")

    version: Literal[1]
    provider: str | None
    cell: int = Field(gt=0, lt=2**63)
    reserved: list[str] = Field(max_length=MAX_HELPER_NAMES)
    definitions: list[_SavedDefinition] = Field(min_length=1, max_length=_MAX_HELPERS)

    def rebuild(self, history: HelperHistory, ledger: PtcNameLedger) -> SessionHelpers:
        # Validate everything before publishing anything. Missing tools, changed
        # pins and stale dependents remain inspectable, not silently rebound.
        reserved = set(self.reserved)
        if (
            len(reserved) != len(self.reserved)
            or sum(len(d.source.encode()) for d in self.definitions) > _MAX_BYTES
        ):
            raise ValueError("Invalid helper registry")
        registry = SessionHelpers(ledger)
        items = []
        for saved in self.definitions:
            entry = saved.parse()
            name = entry.declaration.name
            if (
                name not in reserved
                or name in registry.definitions
                or saved.saved_in > self.cell
                or saved.reuse_cells > min(self.cell - saved.saved_in, saved.calls)
                or any(
                    dep not in reserved
                    for dep, pin in entry.pins.items()
                    if pin.startswith("helper:")
                )
            ):
                raise ValueError("Invalid helper checkpoint")
            registry.definitions[name] = entry
            summary = HelperSummary(
                name,
                name,
                entry.declaration.signature,
                entry.revision,
                saved.author,
                saved.saved_in,
                native=True,
                calls=saved.calls,
                reuse_cells=saved.reuse_cells,
                calls_incomplete=saved.calls_incomplete,
            )
            items.append(HelperRevision(summary, entry.source))
        ledger.restore_helper_names(reserved)
        history.native_restored(HelperCell(self.cell), items)
        return registry


@dataclass(slots=True)
class SessionHelpers:
    """One generation of one agent's working copy. Replaced on conversation reset."""

    ledger: PtcNameLedger
    definitions: dict[str, Definition] = field(default_factory=dict)
    pending: set[str] = field(default_factory=set)

    def checkpoint(self, history: HelperHistory, cell: int, provider: str | None) -> str | None:
        if not self.definitions:
            return None
        summaries = {item.name: item for item in history.summaries() if item.native}
        definitions = []
        for name, entry in self.definitions.items():
            summary = summaries[name]
            definitions.append(
                {
                    "source": entry.declaration.source,
                    "pins": entry.pins,
                    "revision": entry.revision,
                    "author": summary.author,
                    "saved_in": summary.saved_in,
                    "calls": summary.calls,
                    "reuse_cells": summary.reuse_cells,
                    "calls_incomplete": summary.calls_incomplete,
                }
            )
        return json.dumps(
            {
                "version": 1,
                "provider": provider,
                "cell": cell,
                "reserved": sorted(self.ledger.helper_names),
                "definitions": definitions,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def refresh(self, history: HelperHistory, env: HelperEnvironment) -> None:
        if self.definitions:
            history.native_status(_problems(self.definitions, env))

    def reminder(self, env: HelperEnvironment) -> str:
        problems = _problems(self.definitions, env)
        signatures = [
            entry.declaration.signature
            for name, entry in self.definitions.items()
            if name not in problems and len(entry.declaration.signature) <= 160
        ][-4:]
        more = len(self.definitions) - len(problems) - len(signatures)
        lines = ["<fastagent:session-helpers>"]
        if signatures:
            lines.append("Already callable in exec_sandbox: " + "; ".join(signatures) + ".")
        if more:
            lines.append(f"{more} more ready.")
        if problems:
            lines.append(f"{len(problems)} stale or blocked.")
        lines.extend(
            (
                "await helpers() lists session helpers and readiness. Inspect with await helper_source(name).",
                "</fastagent:session-helpers>",
            )
        )
        return "\n".join(lines)

    def plan(self, code: str, env: HelperEnvironment, stored_exec: StoredExec | None) -> HelperPlan:
        if not self.definitions and "@" not in code and not any(n in code for n in HELPER_NAMES):
            return HelperPlan(code, {}, {}, {}, (), strict=False)
        parsed = parse_cell(code)
        edits = {d.name: d for d in parsed.declarations}
        definitions = self.definitions.copy()
        if edits:
            if len(definitions.keys() | edits.keys()) > _MAX_HELPERS:
                raise ValueError(
                    "Limit: 32 session helpers. Inspect await helpers() and forget unused names."
                )
            if len(self.ledger.helper_names | edits.keys()) > MAX_HELPER_NAMES:
                raise ValueError("Limit: 256 distinct helper names in one session. Reuse a name.")
            _bind(edits, definitions, env)
            if sum(len(d.declaration.source.encode()) for d in definitions.values()) > _MAX_BYTES:
                raise ValueError(
                    "Limit: 64 KiB of session helpers. Inspect await helpers() and forget unused names."
                )
        if conflict := parsed.bindings & (definitions.keys() | HELPER_NAMES):
            raise ValueError(
                f"`{min(conflict)}` is reserved. Use @persist to replace a saved helper."
            )

        problems = _problems(definitions, env)
        selected: dict[str, Definition] = {}

        def select(name: str) -> None:
            if name in selected:
                return
            if name in problems:
                raise ValueError(
                    f"`{name}` is {problems[name]}. Inspect await helper_source({name!r}) "
                    "and re-declare to update its dependencies."
                )
            entry = definitions[name]
            for dep, pin in entry.pins.items():
                if pin.startswith("helper:"):
                    select(dep)
            selected[name] = entry

        # A recognized reload can introduce global writes in the *body* of
        # the stored function, not just its top-level name.
        stored = parse_cell(stored_exec.source) if stored_exec else None
        references = parsed.references | (stored.references if stored else frozenset())
        for name in sorted(edits.keys() | (references & definitions.keys())):
            select(name)
        strict = bool(selected or references & HELPER_NAMES)
        if stored_exec and strict and env.reserved(stored_exec.name):
            # The stored definition is fed before the prefix's real store/load.
            # It may not replace either callback (or another sandbox binding).
            raise ValueError(f"Ambiguous exec: `{stored_exec.name}` is already a sandbox name.")
        protected = set(definitions) | HELPER_NAMES
        for definition in selected.values():
            protected.update(definition.declaration.references)
        if conflict := parsed.bindings & protected:
            raise ValueError(f"`{min(conflict)}` is used by a saved helper. Do not rebind it.")
        if stored and (conflict := stored.bindings & protected):
            raise ValueError(f"Ambiguous exec: `{min(conflict)}` is reserved by session helpers.")
        if (
            selected
            and parsed.dynamic
            and (
                not stored_exec
                or not stored
                or stored.dynamic
                or parse_cell(stored_exec.caller).dynamic
            )
        ):
            raise ValueError(
                "Do not mix exec, eval or dynamic namespace access with session helpers."
            )
        return HelperPlan(
            parsed.caller,
            definitions,
            edits,
            problems,
            tuple(selected.values()),
            strict=strict,
            # A fresh, unguessable binding per checkout, never a host callback or tool.
            counter="ptcEntries" + token_hex(16) if selected and parsed.caller.strip() else "",
        )

    def receipt(self, plan: HelperPlan, env: HelperEnvironment) -> str:
        """Finalize the staged overlay. Do not publish until the result renders."""
        lines: list[str] = []
        for name in plan.edits:
            entry = plan.definitions[name]
            old = self.definitions.get(name)
            signature = entry.declaration.signature
            if len(signature) > 160:
                signature = f"{name}(…)"
            if old and old.revision == entry.revision:
                lines.append(f"Unchanged: {signature}")
                continue
            if old:
                lines.append(f"Replaced: {signature} ({old.revision[:10]} → {entry.revision[:10]})")
            else:
                lines.append(f"Saved: {signature}")
            plan.saved[name] = entry.revision[:10]
        for name in sorted(plan.forgotten):
            del plan.definitions[name]
            lines.append(f"Forgotten: {name}")
        plan.problems = _problems(plan.definitions, env)
        newly_unavailable = plan.problems.keys() - _problems(self.definitions, env).keys()
        if newly_unavailable:
            stale = sorted(n for n in newly_unavailable if plan.problems[n].startswith("stale:"))
            blocked = sorted(newly_unavailable - set(stale))
            if stale:
                lines.append("Stale: " + ", ".join(stale) + ". Re-declare to update dependencies.")
            if blocked:
                lines.append("Blocked: " + ", ".join(blocked) + ". See await helpers().")
        if not self.definitions and plan.saved:
            lines.append(
                "Call by name in later cells here. await helpers() lists; "
                "await helper_source(name) inspects; await forget_helper(name) removes on success."
            )
        return "\n".join(lines)

    def commit(self, plan: HelperPlan, cell: HelperCell, history: HelperHistory) -> None:
        for name in plan.saved:
            entry = plan.definitions[name]
            self.ledger.helper_names.add(name)
            history.native_saved(
                cell,
                name=name,
                source=entry.source,
                signature=entry.declaration.signature,
                revision=entry.revision,
            )
        plan.observe(cell, history, cell_ok=True)
        for name in sorted(plan.forgotten):
            history.native_forgotten(cell, name)
        self.definitions = plan.definitions
        history.native_status(plan.problems)


@dataclass(slots=True)
class HelperPlan:
    caller: str
    definitions: dict[str, Definition]
    edits: dict[str, Declaration]
    problems: dict[str, str]
    selected: tuple[Definition, ...]
    strict: bool
    counter: str = ""
    checking_declarations: bool = False
    # Empty is a measured zero. None means execution may have started but no reading survived.
    entered: dict[str, int] | None = field(default_factory=dict)
    forgotten: set[str] = field(default_factory=set)
    saved: dict[str, str] = field(default_factory=dict)

    async def helpers(self) -> dict[str, dict[str, Any]]:
        return {
            name: {
                "signature": entry.declaration.signature,
                "revision": entry.revision[:10],
                "dependencies": list(entry.pins),
                "status": self.problems.get(name, "ready"),
            }
            for name, entry in sorted(self.definitions.items())
        }

    async def helper_source(self, name: str) -> str:
        return self.definitions[name].source

    async def forget_helper(self, name: str) -> bool:
        if name in self.edits:
            raise ValueError(f"Cannot define and forget `{name}` in the same cell.")
        if name not in self.definitions:
            return False
        self.forgotten.add(name)
        return True

    @property
    def source(self) -> str:
        if not self.counter:
            return "\n".join(d.declaration.source for d in self.selected)
        # A bounded list, not an append per invocation. The increment runs only on
        # entry into the body, including for indirect and awaited async calls.
        definitions = [
            d.declaration.instrumented(self.counter, i) for i, d in enumerate(self.selected)
        ]
        definitions.append(f"{self.counter}: list[int] = [0] * {len(self.selected)}")
        return "\n".join(definitions)

    async def measure(self, session: AsyncMontySession) -> None:
        """Read only the generated binding, with checking and without any callbacks."""
        from pydantic_monty import MontyError

        try:
            counts = await session.feed_run(self.counter)
        except MontyError:
            return  # An unavailable measurement cannot turn a completed action into a retry.
        if (
            isinstance(counts, list)
            and len(counts) == len(self.selected)
            and all(type(n) is int and 0 <= n < 2**63 for n in counts)
        ):
            self.entered = {
                d.declaration.name: n for d, n in zip(self.selected, counts, strict=True) if n
            }

    def observe(self, cell: HelperCell, history: HelperHistory, *, cell_ok: bool) -> None:
        for d in self.selected:
            name = d.declaration.name
            count = self.entered.get(name, 0) if self.entered is not None else None
            history.native_entries(cell, name, d.revision, count, cell_ok=cell_ok)

    def metadata(self, *, committed: bool) -> dict[str, Any]:
        # Selection does not imply execution. No arguments, results or source.
        return {
            "version": 1,
            "available": {d.declaration.name: d.revision[:10] for d in self.selected},
            "entered": self.entered,
            "saved": self.saved if committed else {},
            "forgotten": sorted(self.forgotten) if committed else [],
        }

    def diagnostic(self, detail: str) -> str:
        """Map errors back to the dependency feed without counters, then to the saved source."""
        checking = self.checking_declarations
        pattern = (
            r"^ptc\.py:(\d{1,6}):(\d{1,6}):"
            if checking
            else r'^  File "<python-input-1>", line (\d{1,6})(?=, in )'
        )
        notes: list[str] = []

        def original(match: re.Match[str]) -> str:
            line = int(match[1])
            offset = 0
            for i, entry in enumerate(self.selected):
                decl = entry.declaration
                point = decl.entry
                inserted = bool(self.counter) and point.adds_line
                size = decl.source.count("\n") + 1
                if line > size + int(inserted):
                    line -= size + int(inserted)
                    offset += size
                    continue
                if inserted and line > point.line:
                    line -= 1
                if decl.name in self.edits:
                    notes.append(f"In `{decl.name}` at cell line {decl.line + line - 1}:")
                else:
                    notes.append(f"In saved helper {entry.ref}:{line}:")
                if not checking:
                    return f'  File "<python-input-1>", line {offset + line}'
                column = int(match[2])
                if self.counter and not inserted and line == point.line and column > point.column:
                    column -= len(point.probe(self.counter, i))
                return f"ptc.py:{offset + line}:{column}:"
            return match[0]

        detail = re.sub(pattern, original, detail, flags=re.MULTILINE)
        if self.counter and self.counter in detail:
            # Remove inline increments and the matching padding in the underline.
            for i, entry in enumerate(self.selected):
                probe = entry.declaration.entry.probe(self.counter, i)
                if probe in detail:
                    detail = re.sub(
                        re.escape(probe) + r"([^\n]*\n)" + " " * len(probe), r"\1", detail
                    ).replace(probe, "")
        # Type errors lead with the failing line. Runtime frames are outermost first.
        if notes:
            return (notes[0] if checking else notes[-1]) + "\n" + detail
        return detail
