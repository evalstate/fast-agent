"""Lazy cached runtime context-window discovery and outbound max_tokens clamping."""

from __future__ import annotations

import asyncio
import time
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import httpx

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

DEFAULT_RUNTIME_PROBE_TIMEOUT_SECONDS = 2.0
TRANSIENT_PROBE_FAILURE_TTL_SECONDS = 5.0
_MIN_CLAMPED_MAX_TOKENS_FLOOR = 256
_MIN_SAFETY_MARGIN_TOKENS = 1_024
_MEDIA_PLACEHOLDER_TOKENS = 2_000

_RUNTIME_CONTEXT_WINDOW_CACHE: dict[tuple[str, str], int | None] = {}
_TRANSIENT_PROBE_FAILURES: dict[tuple[str, str], float] = {}
_IN_FLIGHT_PROBES: dict[tuple[str, str], asyncio.Future[int | None]] = {}


def clear_runtime_context_window_cache() -> None:
    """Clear cached runtime context-window probe results (primarily for tests)."""
    _RUNTIME_CONTEXT_WINDOW_CACHE.clear()
    _TRANSIENT_PROBE_FAILURES.clear()
    _IN_FLIGHT_PROBES.clear()


def has_definitive_runtime_context_window(base_url: str, wire_model_name: str) -> bool:
    """True when ``(base_url, wire_model_name)`` has a definitive cached probe outcome."""
    cache_key = (base_url.strip().rstrip("/"), wire_model_name.strip())
    return cache_key in _RUNTIME_CONTEXT_WINDOW_CACHE


def is_custom_openai_base_url(base_url: str | None) -> bool:
    """True when ``base_url`` points to a non-default OpenAI-compatible endpoint."""
    if not base_url or not base_url.strip():
        return False
    raw = base_url.strip()
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        hostname = urlsplit(candidate).hostname
    except ValueError:
        return True
    if not hostname:
        return False
    return hostname.rstrip(".").lower() != "api.openai.com"


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.isdigit():
            parsed = int(cleaned)
            return parsed if parsed > 0 else None
    return None


def _extract_entry_context_window(entry: Mapping[str, object]) -> int | None:
    """Extract runtime context limit from a single `/models` entry in priority order."""
    # 1. Explicit input/prompt limit
    for key in ("max_input_tokens", "max_prompt_tokens"):
        if (limit := _positive_int(entry.get(key))) is not None:
            return limit

    # 2. Shared context limit
    for key in ("max_model_len", "n_ctx", "context_length"):
        if (limit := _positive_int(entry.get(key))) is not None:
            return limit

    # 3. Runtime n_ctx inside nested meta (not training n_ctx_train)
    meta = entry.get("meta")
    if isinstance(meta, dict):
        if (limit := _positive_int(meta.get("n_ctx"))) is not None:
            return limit

    return None


def _match_model_entry(
    entries: list[dict[str, object]],
    wire_model_name: str,
) -> dict[str, object] | None:
    target = wire_model_name.strip()
    target_folded = target.casefold()

    # Exact id match
    for entry in entries:
        entry_id = entry.get("id")
        if isinstance(entry_id, str) and entry_id.strip() == target:
            return entry

    # Case-insensitive id match
    for entry in entries:
        entry_id = entry.get("id")
        if isinstance(entry_id, str) and entry_id.strip().casefold() == target_folded:
            return entry

    # Aliases / root match
    for entry in entries:
        root = entry.get("root")
        if isinstance(root, str) and root.strip().casefold() == target_folded:
            return entry
        aliases = entry.get("aliases")
        if isinstance(aliases, list):
            for alias in aliases:
                if isinstance(alias, str) and alias.strip().casefold() == target_folded:
                    return entry

    return None


def parse_model_context_window_from_payload(
    payload: object,
    wire_model_name: str,
) -> tuple[int | None, bool, int]:
    """Parse ``(runtime_window, is_llamacpp, model_count)`` from a ``/models`` JSON payload."""
    raw_items: object
    if isinstance(payload, dict):
        raw_items = payload.get("data")
    elif isinstance(payload, list):
        raw_items = payload
    else:
        return None, False, 0

    if not isinstance(raw_items, list):
        return None, False, 0

    entries = [item for item in raw_items if isinstance(item, dict)]
    if not entries:
        return None, False, 0

    is_llamacpp = any(
        isinstance(item.get("owned_by"), str)
        and str(item.get("owned_by")).strip().casefold() == "llamacpp"
        for item in entries
    )
    matched = _match_model_entry(entries, wire_model_name)
    if matched is not None:
        if (direct_window := _extract_entry_context_window(matched)) is not None:
            return direct_window, is_llamacpp, len(entries)

        # vLLM `--enable-lora` dynamic adapter entries omit `max_model_len` on the
        # child entry and point `"parent"` at the base model entry.
        seen_ids: set[int] = {id(matched)}
        current = matched
        while True:
            parent_ref = current.get("parent")
            if not isinstance(parent_ref, str) or not parent_ref.strip():
                break
            parent_entry = _match_model_entry(entries, parent_ref)
            if parent_entry is None or id(parent_entry) in seen_ids:
                break
            seen_ids.add(id(parent_entry))
            if (parent_window := _extract_entry_context_window(parent_entry)) is not None:
                return parent_window, is_llamacpp, len(entries)
            current = parent_entry

    # Fallback for single-backend servers (or proxy model-alias rewrites) where every
    # non-child root model entry reports the exact same positive context window.
    root_entries = [
        entry
        for entry in entries
        if not (isinstance(entry.get("parent"), str) and str(entry.get("parent")).strip())
    ]
    if root_entries:
        root_windows = [_extract_entry_context_window(entry) for entry in root_entries]
        if all(window is not None for window in root_windows):
            distinct = {window for window in root_windows if window is not None}
            if len(distinct) == 1:
                return next(iter(distinct)), is_llamacpp, len(entries)

    return None, is_llamacpp, len(entries)


def _extract_llamacpp_props_n_ctx(payload: object) -> int | None:
    if not isinstance(payload, dict):
        return None
    defaults = payload.get("default_generation_settings")
    if isinstance(defaults, dict):
        if (n_ctx := _positive_int(defaults.get("n_ctx"))) is not None:
            return n_ctx
    return _positive_int(payload.get("n_ctx"))


def _build_probe_headers(
    api_key: str | None,
    default_headers: Mapping[str, str] | None,
) -> dict[str, str]:
    headers: dict[str, str] = {}
    if default_headers:
        for k, v in default_headers.items():
            headers[str(k)] = str(v)

    has_auth = any(k.lower() == "authorization" for k in headers)
    if not has_auth and api_key:
        stripped = api_key.strip()
        if stripped and stripped.lower() != "ollama":
            headers["Authorization"] = f"Bearer {stripped}"
    return headers


def _server_root_for_props(normalized_base_url: str) -> str:
    if normalized_base_url.lower().endswith("/v1"):
        return normalized_base_url[:-3].rstrip("/")
    return normalized_base_url


async def _probe_endpoint_once(
    *,
    normalized_base_url: str,
    wire_model_name: str,
    headers: dict[str, str],
    timeout_seconds: float,
    transport: httpx.AsyncBaseTransport | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> tuple[int | None, bool]:
    """Return ``(runtime_window, is_definitive)``.

    ``is_definitive`` is True when the server responded cleanly (even if no window
    metadata was exposed), and False on transient transport/cold-start errors so a
    booting vLLM / llama.cpp endpoint can be re-probed after a short TTL.
    """
    deadline = monotonic() + timeout_seconds
    models_url = f"{normalized_base_url}/models"
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            transport=transport,
            follow_redirects=False,
        ) as client:
            response = await client.get(models_url, headers=headers)
            if response.status_code in {401, 403}:
                return None, True
            if response.status_code != 200:
                return None, False
            payload = response.json()
            runtime_window, is_llamacpp, model_count = parse_model_context_window_from_payload(
                payload, wire_model_name
            )
            if runtime_window is not None or not is_llamacpp:
                return runtime_window, True

            remaining = deadline - monotonic()
            if remaining <= 0.05:
                return None, False

            server_root = _server_root_for_props(normalized_base_url)
            props_url = f"{server_root}/props"
            params = {"model": wire_model_name} if model_count > 1 else None
            props_response = await client.get(
                props_url,
                headers=headers,
                params=params,
                timeout=httpx.Timeout(remaining),
            )
            if props_response.status_code in {401, 403, 404, 405}:
                return None, True
            if props_response.status_code != 200:
                return None, False
            return _extract_llamacpp_props_n_ctx(props_response.json()), True
    except Exception:
        return None, False


async def discover_runtime_context_window(
    *,
    base_url: str,
    wire_model_name: str,
    api_key: str | None = None,
    default_headers: Mapping[str, str] | None = None,
    timeout_seconds: float = DEFAULT_RUNTIME_PROBE_TIMEOUT_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> int | None:
    """Lazily probe ``<base_url>/models`` (and ``/props`` for llama.cpp) with caching.

    Definitive responses are cached permanently; transient transport/cold-start errors
    are negatively cached for ``TRANSIENT_PROBE_FAILURE_TTL_SECONDS`` so unreachable
    servers do not add per-request latency while booting backends recover on later turns.
    """
    normalized_base_url = base_url.strip().rstrip("/")
    model_key = wire_model_name.strip()
    if not normalized_base_url or not model_key:
        return None

    cache_key = (normalized_base_url, model_key)
    if cache_key in _RUNTIME_CONTEXT_WINDOW_CACHE:
        return _RUNTIME_CONTEXT_WINDOW_CACHE[cache_key]

    retry_after = _TRANSIENT_PROBE_FAILURES.get(cache_key)
    if retry_after is not None:
        if monotonic() < retry_after:
            return None
        _TRANSIENT_PROBE_FAILURES.pop(cache_key, None)

    loop = asyncio.get_running_loop()
    in_flight = _IN_FLIGHT_PROBES.get(cache_key)
    if in_flight is not None and not in_flight.done() and in_flight.get_loop() is loop:
        return await asyncio.shield(in_flight)

    future: asyncio.Future[int | None] = loop.create_future()
    _IN_FLIGHT_PROBES[cache_key] = future
    try:
        headers = _build_probe_headers(api_key, default_headers)
        result, is_definitive = await _probe_endpoint_once(
            normalized_base_url=normalized_base_url,
            wire_model_name=model_key,
            headers=headers,
            timeout_seconds=min(timeout_seconds, DEFAULT_RUNTIME_PROBE_TIMEOUT_SECONDS),
            transport=transport,
            monotonic=monotonic,
        )
        if result is not None or is_definitive:
            _RUNTIME_CONTEXT_WINDOW_CACHE[cache_key] = result
            _TRANSIENT_PROBE_FAILURES.pop(cache_key, None)
        else:
            _TRANSIENT_PROBE_FAILURES[cache_key] = monotonic() + TRANSIENT_PROBE_FAILURE_TTL_SECONDS
        if not future.done():
            future.set_result(result)
        return result
    except BaseException as exc:
        if not future.done():
            future.set_exception(exc)
        raise
    finally:
        if _IN_FLIGHT_PROBES.get(cache_key) is future:
            _IN_FLIGHT_PROBES.pop(cache_key, None)


def _is_base64_data_uri(value: str) -> bool:
    return value.startswith("data:") and ";base64," in value[:128]


def _is_media_part(mapping: Mapping[object, object]) -> bool:
    part_type = mapping.get("type")
    if part_type in ("image_url", "image", "input_audio"):
        return True
    if part_type == "file":
        if "file_data" in mapping:
            return True
        file_obj = mapping.get("file")
        return isinstance(file_obj, dict) and "file_data" in file_obj
    return False


def _approx_payload_chars_and_media(value: object) -> tuple[int, int]:
    if value is None:
        return 0, 0
    if isinstance(value, str):
        if _is_base64_data_uri(value):
            return 0, 1
        return len(value), 0
    if isinstance(value, (int, float, bool)):
        return 4, 0
    if isinstance(value, dict):
        if _is_media_part(value):
            return 0, 1
        total_chars = 2
        total_media = 0
        for k, v in value.items():
            chars, media = _approx_payload_chars_and_media(v)
            total_chars += len(str(k)) + chars + 3
            total_media += media
        return total_chars, total_media
    if isinstance(value, (list, tuple)):
        total_chars = 2
        total_media = 0
        for item in value:
            chars, media = _approx_payload_chars_and_media(item)
            total_chars += chars
            total_media += media
        return total_chars, total_media
    return len(str(value)), 0


def estimate_chat_payload_tokens(
    messages: Sequence[object],
    tools: Sequence[object] | None = None,
) -> int:
    """Fast conservative prompt-token estimate for outbound OpenAI chat payloads."""
    chars, media_items = _approx_payload_chars_and_media(messages)
    if tools:
        tool_chars, tool_media = _approx_payload_chars_and_media(tools)
        chars += tool_chars
        media_items += tool_media
    estimated = int(chars / 3.5) + (media_items * _MEDIA_PLACEHOLDER_TOKENS)
    return max(1, estimated) + (4 * len(messages))


def clamp_outbound_max_tokens(
    requested_max_tokens: int,
    *,
    context_window: int | None,
    messages: Sequence[object],
    tools: Sequence[object] | None = None,
) -> int:
    """Clamp outbound ``max_tokens`` / ``max_completion_tokens`` to fit ``context_window``.

    Prevents HTTP 400s from either ``max_completion_tokens > max_model_len`` or
    ``prompt_tokens + max_tokens > max_model_len`` when ``prompt_tokens < context_window``.
    """
    if context_window is None or context_window <= 0:
        return requested_max_tokens

    estimated_prompt = estimate_chat_payload_tokens(messages, tools)
    safety_margin = max(_MIN_SAFETY_MARGIN_TOKENS, int(estimated_prompt * 0.05))
    if estimated_prompt < context_window:
        min_floor = min(_MIN_CLAMPED_MAX_TOKENS_FLOOR, max(1, context_window - estimated_prompt))
    else:
        min_floor = min(_MIN_CLAMPED_MAX_TOKENS_FLOOR, context_window)

    available = max(min_floor, context_window - estimated_prompt - safety_margin)
    budget = min(context_window, available)
    return min(requested_max_tokens, budget)
