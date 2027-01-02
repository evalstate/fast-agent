"""Project sandbox arguments into Python and separate, non-copyable text summaries."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SandboxDisplay:
    code: str
    rows: tuple[str, ...] = ()


def is_sandbox_call(name: str | None, metadata: Mapping[str, object] | None = None) -> bool:
    """Match corrected names without stripping an unrelated MCP namespace."""
    if not name or name.casefold() != "exec_sandbox":
        return False
    # An exact, differently cased tool can win during planning. Without a
    # catalog or conflicting metadata, prefer the non-echoing projection.
    return (
        name == "exec_sandbox"
        or not metadata
        or "literal_blocks" in metadata
        or (
            metadata.get("variant") == "code"
            and metadata.get("code_arg") in (None, "code", "input")
        )
    )


def resolve_stream_metadata(
    name: str, resolver: Callable[[str], Mapping[str, object] | None]
) -> Mapping[str, object] | None:
    metadata = resolver(name)
    if metadata is None and name != "exec_sandbox" and is_sandbox_call(name):
        return resolver("exec_sandbox")
    return metadata


def _literal_policy(metadata: Mapping[str, object] | None) -> bool | None:
    # Legacy PTC metadata has no literal flag; no metadata means unknown.
    if metadata and "literal_blocks" in metadata:
        return metadata["literal_blocks"] is not False
    return False if metadata and metadata.get("variant") == "code" else None


def sandbox_display(
    arguments: Mapping[str, object] | None, metadata: Mapping[str, object] | None = None
) -> SandboxDisplay:
    return _project(arguments, _literal_policy(metadata))


def _project(arguments: Mapping[str, object] | None, literal_blocks: bool | None) -> SandboxDisplay:
    if not isinstance(arguments, Mapping):
        arguments = {}
    if literal_blocks is False:
        # Legacy execution reads a single program field and ignores any extras.
        for key in ("code", "input", "__freeform__"):
            code = arguments.get(key)
            if isinstance(code, str) and code.strip():
                return SandboxDisplay(code)
        return SandboxDisplay("", ("Invalid sandbox arguments",))

    from fast_agent.ptc.literals import decode_literals

    if arguments.keys() == {"__freeform__"} and literal_blocks is None:
        arguments = {"input": arguments["__freeform__"]}
    try:
        code, values = decode_literals(arguments)
    except ValueError:
        if literal_blocks is None:
            return SandboxDisplay("", ("Sandbox arguments not displayable",))
        return SandboxDisplay("", ("Invalid sandbox arguments",))

    rows = []
    for name, text in values.items():
        lines = text.count("\n") + int(bool(text) and not text.endswith("\n"))
        size = len(text.encode("utf-8"))
        rows.append(
            f"literal {name} · {lines} line{'s' if lines != 1 else ''}"
            f" · {size} byte{'s' if size != 1 else ''}"
        )
    return SandboxDisplay(code, tuple(rows))


_JSON_STR_SPECIAL_RE = re.compile(r'[\\"]')
_FIELD = re.compile(r'\s*"(code|input)"\s*:\s*')


@dataclass(slots=True)
class SandboxStream:
    """Emit only program deltas. Never buffer a leading map while seeking the code."""

    literal_blocks: bool | None = None
    freeform: bool = False
    raw: bool | None = None
    done: bool = False
    field: str = ""
    header: str = ""
    pending_escape: str = ""
    depth: int = 0
    quoted: bool = False
    escaped: bool = False
    at_line_start: bool = True
    pending_marker: str = ""

    @classmethod
    def for_tool(cls, metadata: Mapping[str, object] | None) -> SandboxStream:
        freeform = bool(metadata and metadata.get("code_format") == "raw")
        return cls(
            literal_blocks=_literal_policy(metadata),
            freeform=freeform,
            raw=False if metadata and not freeform else None,
        )

    def finish(self, wire: str) -> SandboxDisplay:
        """Validate the complete call under the same policy as the preview."""
        from fast_agent.ptc.literals import LITERAL_PREFIX

        # A Python cell can start with a double-quoted dict. A physical marker
        # line cannot be inside a JSON string, even on a fallback transport.
        if self.raw or (self.freeform and "\n" + LITERAL_PREFIX in wire):
            return _project({"input": wire}, self.literal_blocks)
        if self.freeform and not self.field:
            # A leading Python dict may be followed by another statement. Only
            # fall back for a complete, unambiguously non-envelope first object.
            try:
                first, _ = json.JSONDecoder().raw_decode(wire.lstrip())
            except (ValueError, RecursionError):
                first = None
            if isinstance(first, dict) and first.keys().isdisjoint(
                {"input", "code", "literals", "__freeform__"}
            ):
                return _project({"input": wire}, self.literal_blocks)
        if self.literal_blocks is False:
            try:
                arguments = json.loads(wire)
            except (ValueError, RecursionError):
                # Legacy Chat Completions accepts a complete program even
                # when the enclosing object is missing its closing brace.
                from pydantic_core import from_json

                try:
                    arguments = from_json(wire, allow_partial=True)
                except ValueError:
                    arguments = {}
        else:
            from fast_agent.llm.provider.ptc_arguments import parse_literal_arguments

            arguments = parse_literal_arguments(wire)
        return _project(arguments, self.literal_blocks)

    def feed(self, delta: str) -> str:
        if self.done or not delta:
            return ""
        if self.raw is None:
            # Chat providers can wrap an advertised freeform tool in JSON.
            # Wait for the first member; {'x': 1} is still raw Python.
            delta = self.header + delta
            stripped = delta.lstrip()
            if not stripped:
                self.header = delta[-128:]
                return ""
            if stripped.startswith("{"):
                member = stripped[1:].lstrip()
                if not member:
                    self.header = delta if len(delta) <= 128 else "{"
                    return ""
                self.raw = not member.startswith('"')
            else:
                self.raw = True
            self.header = ""

        if self.raw:
            return self._before_marker(delta) if self.literal_blocks is not False else delta
        if not self.field:
            delta = self._seek_program(delta)
            if not delta:
                return ""
        if self.field != "input" or self.literal_blocks is False:
            return self._decode_json_string_chunk(delta)

        # A single replacement event can contain the whole JSON input fallback.
        # Stop at the first header rather than parsing every escape in the file.
        parts = []
        for start in range(0, len(delta), 4096):
            text = self._decode_json_string_chunk(delta[start : start + 4096])
            parts.append(self._before_marker(text))
            if self.done:
                self.pending_escape = ""
                break
        return "".join(parts)

    def _before_marker(self, delta: str) -> str:
        # Split on LF only and before CR/ANSI normalization. Withhold a possible
        # marker across deltas so neither header nor payload flashes as Python.
        from fast_agent.ptc.literals import LITERAL_PREFIX

        text = self.pending_marker + delta
        self.pending_marker = ""
        start = 0 if self.at_line_start else text.find("\n") + 1
        if not self.at_line_start and not start:
            return text
        if text.startswith(LITERAL_PREFIX, start):
            self.done = True
            return text[:start]
        if (header := text.find("\n" + LITERAL_PREFIX, start)) != -1:
            self.done = True
            return text[: header + 1]
        last = text.rfind("\n") + 1
        self.at_line_start = LITERAL_PREFIX.startswith(text[last:])
        if self.at_line_start:
            self.pending_marker = text[last:]
            return text[:last]
        return text

    def _seek_program(self, delta: str) -> str:
        # A literal named "code" can precede the actual program. Match a key
        # only at depth one and only at the start of an object member.
        index = 0
        while index < len(delta):
            # Skip untrusted map text in bulk, retaining only quote/escape state.
            if self.quoted and not self.escaped and self.depth > 1:
                special = _JSON_STR_SPECIAL_RE.search(delta, index)
                if special is None:
                    return ""
                index = special.start()
            char = delta[index]
            index += 1
            if self.depth == 0 and not char.isspace() and char != "{":
                self.done = True
                return ""
            if self.quoted:
                if self.escaped:
                    self.escaped = False
                elif char == "\\":
                    self.escaped = True
                elif char == '"':
                    self.quoted = False
            elif char == '"':
                if self.depth == 1 and (match := _FIELD.fullmatch(self.header)):
                    self.field = match[1]
                    return delta[index:]
                self.quoted = True
            elif char in "{[":
                self.depth += 1
                continue
            elif char in "}]":
                self.depth -= 1
                if self.depth <= 0:
                    self.done = True
                    return ""
            elif char == "," and self.depth == 1:
                self.header = ""
                continue
            if self.depth == 1 and len(self.header) < 128 and (self.quoted or not char.isspace()):
                self.header += char
        return ""

    def _decode_json_string_chunk(self, delta: str) -> str:
        chunk = self.pending_escape + delta if self.pending_escape else delta
        self.pending_escape = ""
        n = len(chunk)
        i = 0
        parts: list[str] = []
        while i < n:
            match = _JSON_STR_SPECIAL_RE.search(chunk, i)
            if match is None:
                parts.append(chunk[i:])
                break
            pos = match.start()
            if pos > i:
                parts.append(chunk[i:pos])
            ch = chunk[pos]
            if ch == '"':
                self.done = True
                break
            # Retain only an incomplete escape. Ask the standard decoder to
            # validate each escape and combine UTF-16 surrogate pairs.
            end = pos + (6 if chunk.startswith("\\u", pos) else 2)
            if re.match(r"\\u[dD][89aAbB]", chunk[pos : pos + 4]):
                end += 6
            if end > n:
                self.pending_escape = chunk[pos:]
                break
            try:
                escaped = json.loads('"' + chunk[pos:end] + '"')
                escaped.encode("utf-8")
            except ValueError:
                self.done = True
                break
            parts.append(escaped)
            i = end
        return "".join(parts)
