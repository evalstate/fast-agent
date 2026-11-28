"""Shared normalization helpers for session trace exporters."""

import json
import time
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime, timedelta, timezone
from importlib.metadata import PackageNotFoundError, version

from mcp_types import (
    AudioContent,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
)

from fast_agent.constants import FAST_AGENT_USAGE
from fast_agent.llm.usage_tracking import UsageReport
from fast_agent.privacy.sanitizer import (
    RedactionAccumulator,
    RedactionSummary,
    SanitizedText,
    TraceSanitizer,
)
from fast_agent.types import PromptMessageExtended
from fast_agent.utils.count_display import format_count


def normalize_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def parse_timestamp(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return normalize_utc(value)
    if isinstance(value, str):
        normalized = value.replace("Z", "+00:00")
        try:
            return normalize_utc(datetime.fromisoformat(normalized))
        except ValueError:
            return None
    if isinstance(value, int | float) and not isinstance(value, bool):
        return datetime.fromtimestamp(value, tz=timezone.utc)
    return None


def message_timestamp(message: Mapping[object, object]) -> datetime | None:
    for key in ("timestamp", "created_at", "started_at", "completed_at"):
        timestamp = parse_timestamp(message.get(key))
        if timestamp is not None:
            return timestamp
    return None


def utc_timestamp_millis(value: datetime) -> str:
    return normalize_utc(value).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def unix_timestamp_or_none(value: datetime | None) -> int | None:
    if value is None:
        return None
    return int(normalize_utc(value).timestamp())


def iso_timestamp_or_none(value: datetime | None) -> str | None:
    return value.isoformat().replace("+00:00", "Z") if value is not None else None


def elapsed_ms(started_at: datetime | None, completed_at: datetime | None) -> int | None:
    if started_at is None or completed_at is None:
        return None
    delta_ms = (normalize_utc(completed_at) - normalize_utc(started_at)).total_seconds() * 1000
    if delta_ms <= 0:
        return None
    return round(delta_ms)


def resolve_package_version(version_lookup: Callable[[str], str] = version) -> str:
    try:
        return version_lookup("fast-agent-mcp")
    except PackageNotFoundError:
        return "unknown"


def base64_data_url(mime_type: str, data: str) -> str:
    return f"data:{mime_type};base64,{data}"


def image_data_url(image: ImageContent) -> str:
    return base64_data_url(image.mime_type, image.data)


def text_block_strings(blocks: Iterable[object]) -> list[str]:
    return [block.text for block in blocks if isinstance(block, TextContent)]


def channel_texts(message: PromptMessageExtended, channel: str) -> list[str]:
    blocks = (message.channels or {}).get(channel)
    if not blocks:
        return []
    return text_block_strings(blocks)


def channel_text(message: PromptMessageExtended, channel: str) -> str | None:
    return "\n".join(channel_texts(message, channel)) or None


def content_mime_type(block: ContentBlock) -> str | None:
    if isinstance(block, (AudioContent, ImageContent, ResourceLink)):
        return block.mime_type
    if isinstance(block, EmbeddedResource):
        return block.resource.mime_type
    return None


def content_filename(block: ContentBlock) -> str | None:
    if isinstance(block, ResourceLink):
        uri = block.uri
    elif isinstance(block, EmbeddedResource):
        uri = block.resource.uri
    else:
        return None

    uri_str = str(uri)
    filename = uri_str.rsplit("/", 1)[-1] if "/" in uri_str else uri_str
    return filename or None


def compact_dict[V](mapping: Mapping[str, V | None]) -> dict[str, V]:
    return {key: value for key, value in mapping.items() if value is not None}


def object_mapping(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {key: item for key, item in value.items() if isinstance(key, str)}


def string_field(mapping: Mapping[str, object] | None, key: str) -> str | None:
    if mapping is None:
        return None
    value = mapping.get(key)
    return value if isinstance(value, str) and value else None


def string_list_field(mapping: Mapping[str, object] | None, key: str) -> list[str]:
    if mapping is None:
        return []
    value = mapping.get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def int_field(mapping: Mapping[str, object] | None, key: str) -> int | None:
    if mapping is None:
        return None
    value = mapping.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def float_field(mapping: Mapping[str, object] | None, key: str) -> float | None:
    if mapping is None:
        return None
    value = mapping.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def milliseconds_field(mapping: Mapping[str, object] | None, key: str) -> int | None:
    value = float_field(mapping, key)
    if value is None:
        return None
    return max(0, round(value))


def json_arguments(arguments: object) -> str:
    if arguments is None:
        arguments = {}
    return json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))


def json_channel_values(
    message: PromptMessageExtended,
    channel: str,
) -> list[object]:
    values: list[object] = []
    for text in channel_texts(message, channel):
        try:
            values.append(json.loads(text))
        except json.JSONDecodeError:
            continue
    return values


def json_channel_payloads(
    message: PromptMessageExtended,
    channel: str,
) -> list[dict[str, object]]:
    return [
        parsed
        for value in json_channel_values(message, channel)
        if (parsed := object_mapping(value)) is not None
    ]


def first_json_channel_object(
    message: PromptMessageExtended,
    channel: str,
) -> dict[str, object] | None:
    payloads = json_channel_payloads(message, channel)
    return payloads[0] if payloads else None


def last_json_channel_object(
    message: PromptMessageExtended,
    channel: str,
) -> dict[str, object] | None:
    payloads = json_channel_payloads(message, channel)
    return payloads[-1] if payloads else None


def message_usage_report(
    message: PromptMessageExtended,
    *,
    require_last_payload_object: bool = False,
) -> UsageReport | None:
    if require_last_payload_object:
        values = json_channel_values(message, FAST_AGENT_USAGE)
        payload = object_mapping(values[-1]) if values else None
    else:
        payload = last_json_channel_object(message, FAST_AGENT_USAGE)
    if payload is None:
        return None
    try:
        return UsageReport.model_validate(payload)
    except ValueError:
        return None


class TraceSanitization:
    """Cache-backed text/JSON privacy sanitization with optional progress reporting."""

    def __init__(
        self,
        sanitizer: TraceSanitizer,
        *,
        total_texts: int = 0,
        total_characters: int = 0,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._sanitizer = sanitizer
        self._redactions = RedactionAccumulator(model=sanitizer.model_info)
        self._cache: dict[str, SanitizedText] = {}
        self._started = time.perf_counter()
        self._total_texts = total_texts
        self._total_characters = total_characters
        self._processed_texts = 0
        self._processed_characters = 0
        self._last_progress_percent = -1
        self._progress_callback = progress_callback
        if total_texts > 0:
            self._emit_progress(
                "Privacy filter: sanitizing "
                f"{format_count(total_texts, 'text value')}, "
                f"{format_count(total_characters, 'character')} total..."
            )

    def text(self, value: str) -> str:
        sanitized = self._cache.get(value)
        if sanitized is None:
            sanitized = self._sanitizer.sanitize_text(value)
            self._cache[value] = sanitized
            self._processed_texts += 1
            self._processed_characters += len(value)
            self._emit_overall_progress()
        self._redactions.add(sanitized.spans)
        return sanitized.text

    def value(self, obj: object) -> object:
        if isinstance(obj, str):
            return self.text(obj)
        if isinstance(obj, list):
            return [self.value(item) for item in obj]
        if isinstance(obj, dict):
            return {key: self.value(item) for key, item in obj.items()}
        return obj

    def summary(self, *, include_elapsed: bool = True) -> RedactionSummary:
        if include_elapsed:
            self._redactions.elapsed = timedelta(seconds=time.perf_counter() - self._started)
        return self._redactions.summary()

    def _emit_overall_progress(self) -> None:
        if self._progress_callback is None or self._total_texts <= 0:
            return
        percent = min(100, round((self._processed_texts / self._total_texts) * 100))
        if (
            self._processed_texts not in (1, self._total_texts)
            and percent < self._last_progress_percent + 5
        ):
            return
        self._last_progress_percent = percent
        self._emit_progress(
            "Privacy filter: overall "
            f"{self._processed_texts:,} of {format_count(self._total_texts, 'text value')} "
            f"({percent}%, "
            f"{self._processed_characters:,} of "
            f"{format_count(self._total_characters, 'character')})..."
        )

    def _emit_progress(self, message: str) -> None:
        if self._progress_callback is not None:
            self._progress_callback(message)


class TraceSanitizationPlan:
    """Dry-run accumulator counting unique texts and character volume before sanitization."""

    def __init__(self) -> None:
        self._seen: set[str] = set()
        self.unique_text_count = 0
        self.total_characters = 0

    def text(self, value: str) -> str:
        if value not in self._seen:
            self._seen.add(value)
            self.unique_text_count += 1
            self.total_characters += len(value)
        return value


type TextSanitizer = TraceSanitization | TraceSanitizationPlan


def sanitize_text_with(sanitization: TextSanitizer | None, text: str) -> str:
    if sanitization is None or not text:
        return text
    return sanitization.text(text)
