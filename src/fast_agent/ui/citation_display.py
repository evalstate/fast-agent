from __future__ import annotations

import json
from dataclasses import dataclass
from json import JSONDecodeError
from typing import TYPE_CHECKING, Protocol, runtime_checkable
from urllib.parse import SplitResult, urlsplit, urlunsplit

from rich.style import Style
from rich.text import Text

from fast_agent.constants import ANTHROPIC_CITATIONS_CHANNEL, ANTHROPIC_SERVER_TOOLS_CHANNEL
from fast_agent.utils.text import strip_casefold

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence

    from fast_agent.types import PromptMessageExtended


type JsonObject = dict[str, object]


@runtime_checkable
class _TextPayloadBlock(Protocol):
    text: str


@dataclass(frozen=True)
class CitationSource:
    index: int
    title: str | None
    url: str | None
    source: str | None

    @property
    def display_title(self) -> str:
        return self.title or self.source or f"Source {self.index}"


_WEB_TOOL_BADGE_ORDER = ("web_search", "web_fetch")


def _iter_channel_payloads(
    channels: Mapping[str, Sequence[object]] | None,
    channel_name: str,
) -> list[JsonObject]:
    if not channels:
        return []

    channel_blocks = channels.get(channel_name)
    if not channel_blocks:
        return []

    payloads: list[JsonObject] = []
    for block in channel_blocks:
        if not isinstance(block, _TextPayloadBlock):
            continue
        text = block.text
        if not isinstance(text, str) or not text:
            continue
        try:
            decoded = json.loads(text)
        except JSONDecodeError:
            continue

        payload = _json_object(decoded)
        if payload is not None:
            payloads.append(payload)
        elif isinstance(decoded, list):
            payloads.extend(
                item_payload for item in decoded if (item_payload := _json_object(item)) is not None
            )

    return payloads


def _json_object(value: object) -> JsonObject | None:
    if not isinstance(value, dict):
        return None
    return {key: item for key, item in value.items() if isinstance(key, str)}


def _string_field(payload: JsonObject, key: str) -> str | None:
    value = payload.get(key)
    return value if isinstance(value, str) else None


def _normalize_url(url: str | None) -> str | None:
    if not url:
        return None
    normalized = url.strip()
    if not normalized:
        return None

    try:
        split = urlsplit(normalized)
    except ValueError:
        return normalized

    if not split.scheme or not split.netloc:
        return normalized

    scheme = strip_casefold(split.scheme)
    netloc = _normalize_netloc(split, scheme)
    path = split.path or "/"
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/")

    return urlunsplit((scheme, netloc, path, split.query, ""))


def _normalize_netloc(split: SplitResult, scheme: str) -> str:
    netloc = strip_casefold(split.netloc)
    default_port = {"http": 80, "https": 443}.get(scheme)
    if default_port is None:
        return netloc
    try:
        port = split.port
    except ValueError:
        return netloc
    if port == default_port:
        return netloc.rsplit(f":{default_port}", 1)[0]
    return netloc


def _metadata_key_part(value: str | None) -> str:
    return strip_casefold(value) if value is not None else ""


def _citation_source_key(
    *,
    title: str | None,
    source: str | None,
    normalized_url: str | None,
) -> tuple[str, str] | tuple[str, str, str] | None:
    if normalized_url:
        return ("url", normalized_url)

    title_key = _metadata_key_part(title)
    source_key = _metadata_key_part(source)
    if not title_key and not source_key:
        return None
    return ("meta", title_key, source_key)


def collect_citation_sources(message: "PromptMessageExtended") -> list[CitationSource]:
    payloads = _iter_channel_payloads(message.channels, ANTHROPIC_CITATIONS_CHANNEL)
    if not payloads:
        return []

    seen: set[tuple[str, str] | tuple[str, str, str]] = set()
    sources: list[CitationSource] = []

    for payload in payloads:
        title = _string_field(payload, "title")
        source = _string_field(payload, "source")

        raw_url = _string_field(payload, "url")
        normalized_url = _normalize_url(raw_url)

        key = _citation_source_key(
            title=title,
            source=source,
            normalized_url=normalized_url,
        )
        if key is None:
            continue
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            CitationSource(
                index=len(sources) + 1,
                title=title,
                url=normalized_url,
                source=source,
            )
        )

    return sources


def _render_sources_text(
    message: "PromptMessageExtended",
    *,
    leading_breaks: int,
) -> Text | None:
    sources = collect_citation_sources(message)
    if not sources:
        return None

    rendered = Text("\n" * leading_breaks + "Sources\n")
    for source in sources:
        rendered.append(" ")
        rendered.append(f"[{source.index}]", style="bright_green")
        rendered.append(f" {source.display_title}", style="bright_white")
        if source.url:
            rendered.append(" — ", style="bright_white")
            rendered.append(source.url, style="bright_blue underline")
        rendered.append("\n")

    # Rich preserves this range when the display combines citations with other
    # post-turn messages. Live views can fold just the list, without parsing prose.
    rendered.stylize(Style(meta={"fast_agent.source_count": len(sources)}))
    return rendered


def split_citation_blocks(text: Text) -> Iterator[tuple[Text, int]]:
    """Yield display blocks with a source count of zero for ordinary text."""
    start = 0
    for span in text.spans:
        if not isinstance(span.style, Style):
            continue
        count = span.style.meta.get("fast_agent.source_count")
        if not isinstance(count, int) or count <= 0:
            continue
        if span.start > start:
            yield text[start : span.start], 0
        yield text[span.start : span.end], count
        start = span.end
    if start < len(text):
        yield text[start:] if start else text, 0


def render_sources_additional_text(message: "PromptMessageExtended") -> Text | None:
    """Render citations as styled multi-line text for post-answer console output."""
    return _render_sources_text(message, leading_breaks=2)


def render_sources_pre_content(message: "PromptMessageExtended") -> Text | None:
    """Render citations as styled multi-line text for pre-answer console output."""
    return _render_sources_text(message, leading_breaks=0)


@dataclass(frozen=True)
class WebToolUse:
    name: str
    tool_use_id: str | None
    status: str | None
    detail: str


def collect_web_tool_uses(message: "PromptMessageExtended") -> list[WebToolUse]:
    """Provider-executed calls in transcript order, excluding result blocks."""
    calls = []
    for payload in _iter_channel_payloads(message.channels, ANTHROPIC_SERVER_TOOLS_CHANNEL):
        name = _string_field(payload, "name")
        if payload.get("type") != "server_tool_use" or name not in _WEB_TOOL_BADGE_ORDER:
            continue
        inputs = _json_object(payload.get("input")) or {}
        queries = payload.get("queries")
        detail = _string_field(inputs, "query") or _string_field(inputs, "url") or ""
        if isinstance(queries, list):
            detail = "\n".join(q for q in queries if isinstance(q, str)) or detail
        calls.append(
            WebToolUse(name, _string_field(payload, "id"), _string_field(payload, "status"), detail)
        )
    return calls


def web_tool_badges(message: "PromptMessageExtended") -> list[str]:
    counts = dict.fromkeys(_WEB_TOOL_BADGE_ORDER, 0)
    for call in collect_web_tool_uses(message):
        counts[call.name] += 1
    return [f"{name} x{counts[name]}" for name in _WEB_TOOL_BADGE_ORDER if counts[name]]
