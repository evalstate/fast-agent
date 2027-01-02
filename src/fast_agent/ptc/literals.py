"""Call-local text for PTC. Frame raw input before interpreting any of it as Python."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

LITERAL_NAMES = frozenset({"literal", "literals"})
LITERAL_PREFIX = "# %% literal:"
_MAX_ENTRIES = 64
_MAX_BYTES = 4 * 1024 * 1024
_NAME = re.compile(r"[A-Za-z_][A-Za-z_0-9]{0,63}")
_HEADER = re.compile("^" + LITERAL_PREFIX, re.MULTILINE)
_HEADER_END = re.compile(rf"({_NAME.pattern})(?:\r?\n|\Z)")
# Only unescape bodies, *after* locating the next header. Keep any other backslashes.
_ESCAPE = re.compile(r"^\\(?=\\*# %% literal:)", re.MULTILINE)
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_INVALID_NAME = "Literal names must match [A-Za-z_][A-Za-z0-9_]{0,63}."
_TOO_LARGE = "Literal values exceed 4 MiB of UTF-8 text in this call."


def _remaining(remaining: int, value: str) -> int:
    if len(value) > remaining:
        raise ValueError(_TOO_LARGE)
    try:
        remaining -= len(value.encode("utf-8"))
    except UnicodeEncodeError:
        raise ValueError("Invalid Unicode in literal text.") from None
    if remaining < 0:
        raise ValueError(_TOO_LARGE)
    return remaining


def _blocks(raw: str) -> tuple[str, dict[str, str]]:
    headers = _HEADER.finditer(raw)
    header = next(headers, None)
    if header is None:
        return raw, {}
    program = raw[: header.start()]
    values: dict[str, str] = {}
    remaining = _MAX_BYTES
    while header is not None:
        end = _HEADER_END.match(raw, header.end())
        if not end:
            raise ValueError(
                _INVALID_NAME + " To include a header as data, add a leading backslash."
            )
        name = end[1]
        if name in values:
            raise ValueError("Duplicate literal block name.")
        if len(values) >= _MAX_ENTRIES:
            raise ValueError("At most 64 literals are allowed per call.")
        header = next(headers, None)
        stop = header.start() if header else len(raw)
        # Bound the slice even before unescaping: at most one extra byte per prefix.
        if stop - end.end() > remaining + remaining // len(LITERAL_PREFIX):
            raise ValueError(_TOO_LARGE)
        value = _ESCAPE.sub("", raw[end.end() : stop])
        remaining = _remaining(remaining, value)
        values[name] = value
    return program, values


def _mapping(data: object) -> dict[str, str]:
    if not isinstance(data, dict):
        raise ValueError("`literals` must be a map of names to strings.")
    if len(data) > _MAX_ENTRIES:
        raise ValueError("At most 64 literals are allowed per call.")
    remaining = _MAX_BYTES
    for name, value in data.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(_INVALID_NAME)
        if not isinstance(value, str):
            raise ValueError("Literal values must be strings.")
        remaining = _remaining(remaining, value)
    return data.copy()


def decode_literals(
    arguments: Mapping[str, object], *, default_field: str = "code"
) -> tuple[str, dict[str, str]]:
    """Decode exactly one envelope. Values are never parsed, interpolated or persisted."""
    if not arguments:
        raise ValueError(
            "Empty, incomplete or invalid tool arguments. "
            f"`{default_field}` must be a non-empty string of Python source."
        )
    if arguments.keys() not in ({"input"}, {"code"}, {"code", "literals"}):
        raise ValueError("Pass either `input` alone or `code` with optional `literals`.")
    freeform = "input" in arguments
    field = "input" if freeform else "code"
    program = arguments[field]
    if not isinstance(program, str):
        raise ValueError(f"`{field}` must be a non-empty string of Python source.")
    if freeform:
        program, values = _blocks(program)
    else:
        values = _mapping(arguments.get("literals", {}))
    if not program or program.isspace():
        raise ValueError(f"`{field}` must be a non-empty string of Python source.")
    if _SURROGATE.search(program):
        raise ValueError("Invalid Unicode in Python source.")
    return program, values
