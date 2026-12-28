"""Lossless UTF-8 boundaries and serialized budgets for model output pages."""

from __future__ import annotations

import codecs
import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path
    from typing import BinaryIO

_OUTPUT_SEARCH_CHUNK_BYTES: Final = 64 * 1024


@dataclass(frozen=True, slots=True)
class OutputPage:
    offset: int
    next_offset: int
    returned_bytes: int
    total_bytes: int
    text: str
    at_end: bool
    match_count: int | None = None


type OutputPagePayload = Callable[[OutputPage], dict[str, object]]


class OutputPageBudgetError(ValueError):
    """The requested page cannot fit without losing output."""


def read_output_page(
    path: Path,
    *,
    offset: int,
    limit: int,
    query: str | None,
    model_byte_limit: int,
    payload: OutputPagePayload,
) -> tuple[OutputPage, str]:
    """Read an output page whose JSON, including the envelope, fits the model limit."""
    with path.open("rb") as output:
        total = os.fstat(output.fileno()).st_size
        offset = min(offset, total)
        limit = min(limit, model_byte_limit)
        output.seek(offset)
        if query is not None:
            return _query_page(
                output,
                offset=offset,
                total=total,
                limit=limit,
                query=query,
                budget=model_byte_limit,
                payload=payload,
            )

        candidate = output.read(min(limit, total - offset))

    return _fit_byte_prefix(
        candidate,
        offset=offset,
        total=total,
        complete=offset + len(candidate) == total,
        budget=model_byte_limit,
        payload=payload,
    )


def _fit_page(
    count: int,
    make_page: Callable[[int], OutputPage],
    *,
    budget: int,
    payload: OutputPagePayload,
) -> tuple[OutputPage, str] | None:
    """Fit a prefix without rereading the spool; decimal offsets and JSON escapes count."""

    def render(prefix: int) -> tuple[OutputPage, str]:
        page = make_page(prefix)
        return page, json.dumps(payload(page), indent=2, ensure_ascii=False)

    full = render(count)
    if len(full[1].encode("utf-8")) <= budget:
        return full

    best = render(0)
    if len(best[1].encode("utf-8")) > budget:
        return None
    lo, hi = 0, count
    while hi - lo > 1:
        mid = (lo + hi) // 2
        candidate = render(mid)
        if len(candidate[1].encode("utf-8")) <= budget:
            lo, best = mid, candidate
        else:
            hi = mid
    return best


def _fit_byte_prefix(
    blob: bytes,
    *,
    offset: int,
    total: int,
    complete: bool,
    budget: int,
    payload: OutputPagePayload,
    next_match: int | None = None,
    match_count: int | None = None,
) -> tuple[OutputPage, str]:
    def make_page(count: int) -> OutputPage:
        # final=False defers an incomplete trailing UTF-8 character, but still
        # replaces invalid input and reports the number of source bytes consumed.
        content, consumed = codecs.utf_8_decode(
            blob[:count], "replace", complete and count == len(blob)
        )
        end = offset + consumed if next_match is None else next_match
        return OutputPage(offset, end, consumed, total, content, end == total, match_count)

    fitted = _fit_page(len(blob), make_page, budget=budget, payload=payload)
    if fitted is None:
        raise OutputPageBudgetError(
            "The read_output JSON envelope does not fit; increase the model output budget."
        )
    if fitted[0].returned_bytes == 0 and (offset < total or match_count):
        raise OutputPageBudgetError(
            "No complete UTF-8 character fits in this read_output page; "
            "increase 'limit' or the model output budget."
        )
    return fitted


def _query_page(
    output: BinaryIO,
    *,
    offset: int,
    total: int,
    limit: int,
    query: str,
    budget: int,
    payload: OutputPagePayload,
) -> tuple[OutputPage, str]:
    selected = bytearray()
    starts: list[int] = []
    ends = [0]
    match_count = 0
    deferred: int | None = None
    second_match: int | None = None
    first_prefix = b""

    # Scan once for the total match count, retaining only the page-sized prefix.
    for matched, start, _, prefix, size in iter_output_search_lines(
        output,
        base_offset=offset,
        scan_bytes=total - offset,
        query=query,
        prefix_limit=limit,
    ):
        if not matched:
            continue
        match_count += 1
        if match_count == 1:
            first_prefix = prefix
        elif match_count == 2:
            second_match = start
        if deferred is not None:
            continue
        if size > limit - len(selected):
            deferred = start
            continue
        selected.extend(prefix)
        starts.append(start)
        ends.append(len(selected))

    def make_page(count: int) -> OutputPage:
        next_start = starts[count] if count < len(starts) else deferred
        end = total if next_start is None else next_start
        size = ends[count]
        content = selected[:size].decode("utf-8", errors="replace")
        return OutputPage(offset, end, size, total, content, end == total, match_count)

    fitted = _fit_page(len(starts), make_page, budget=budget, payload=payload)
    if fitted is not None and (fitted[0].returned_bytes or not match_count):
        return fitted
    if not match_count:
        raise OutputPageBudgetError(
            "The read_output JSON envelope does not fit; increase the model output budget."
        )

    # If even the first line is too long, return a prefix of that match and
    # continue at the next match. Never partially consume a later line.
    return _fit_byte_prefix(
        first_prefix,
        offset=offset,
        total=total,
        complete=bool(starts),
        budget=budget,
        # next_offset continues the search; a plain read at this offset recovers
        # the complete matching line, even when the match itself is past the prefix.
        payload=lambda page: {
            **payload(page),
            "truncated_match_offset": starts[0] if starts else deferred,
            "recovery": "Use truncated_match_offset as offset without query to read this line.",
        },
        next_match=total if second_match is None else second_match,
        match_count=match_count,
    )


class _OutputSearchLine:
    def __init__(self, *, query: str, prefix_limit: int) -> None:
        self._query = query
        self._query_overlap = max(len(query) - 1, 0)
        self._prefix_limit = prefix_limit
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._search_tail = ""
        self._prefix = bytearray()
        self._encoded_bytes = 0
        self._matched = False

    def feed(self, payload: bytes, *, final: bool) -> None:
        text = self._decoder.decode(payload, final=final)
        candidate = self._search_tail + text
        if not self._matched and self._query in candidate:
            self._matched = True
        self._search_tail = candidate[-self._query_overlap :] if self._query_overlap else ""
        encoded = text.encode("utf-8")
        self._encoded_bytes += len(encoded)
        remaining = self._prefix_limit - len(self._prefix)
        if remaining > 0:
            self._prefix.extend(encoded[:remaining])

    def result(self) -> tuple[bool, bytes, int]:
        return self._matched, bytes(self._prefix), self._encoded_bytes


def iter_output_search_lines(
    output: BinaryIO,
    *,
    base_offset: int,
    scan_bytes: int,
    query: str,
    prefix_limit: int,
) -> Iterator[tuple[bool, int, int, bytes, int]]:
    line = _OutputSearchLine(query=query, prefix_limit=prefix_limit)
    line_has_data = False
    line_start = base_offset
    position = base_offset
    remaining_bytes = scan_bytes
    while remaining_bytes > 0:
        chunk = output.read(min(_OUTPUT_SEARCH_CHUNK_BYTES, remaining_bytes))
        if not chunk:
            break
        remaining_bytes -= len(chunk)
        cursor = 0
        while cursor < len(chunk):
            newline = chunk.find(b"\n", cursor)
            end = len(chunk) if newline < 0 else newline + 1
            fragment = chunk[cursor:end]
            line.feed(fragment, final=newline >= 0)
            line_has_data = True
            position += len(fragment)
            cursor = end
            if newline >= 0:
                matched, prefix, encoded_bytes = line.result()
                yield matched, line_start, position, prefix, encoded_bytes
                line = _OutputSearchLine(query=query, prefix_limit=prefix_limit)
                line_has_data = False
                line_start = position

    if line_has_data:
        line.feed(b"", final=True)
        matched, prefix, encoded_bytes = line.result()
        yield matched, line_start, position, prefix, encoded_bytes
