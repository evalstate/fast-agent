"""Fit inline wire-request images into a provider's request budget.

Long screenshot-heavy sessions can accumulate tens of megabytes of base64 image
payloads well before hitting a model's token context limit, because multimodal
models bill images at ~1,000-1,600 tokens regardless of PNG byte size.

``RequestImageFitter`` operates only on outbound wire payloads (Chat Completions
``messages``, Anthropic/Copilot ``messages`` including nested ``tool_result``
blocks, and OpenAI/Copilot ``responses`` ``input`` items). Canonical agent
history is never mutated.

Fitting is deterministic per image digest so prefix-based prompt caches see
identical image bytes on consecutive turns. When a low-water mark is configured,
request-budget overflow omits images that save bytes, oldest first, toward the
low-water mark. It remembers those evictions while conversation history
continues monotonically, avoiding per-turn cache invalidation.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import re
from collections import OrderedDict
from dataclasses import dataclass, field
from itertools import islice
from typing import Any, Final, Literal

from PIL import Image, ImageOps

from fast_agent import trace

IMAGE_OMITTED_PLACEHOLDER: Final = (
    "[Earlier image omitted from this request to stay within the provider's "
    "request size limit. Refer to earlier assistant notes about it or re-attach "
    "the image if you need to inspect it again.]"
)

_JPEG_QUALITY: Final = 85
_URL_WIRE_ALLOWANCE: Final = 512
_CACHE_MAX_ENTRIES: Final = 256
_KEEP_FORMATS: Final[dict[str, str]] = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
}

WireImageFormat = Literal["chat_completions", "messages", "responses"]
IMAGE_DESCRIPTOR_FIELDS = ("sha256", "mime_type", "size_bytes", "width", "height")


@dataclass(frozen=True, slots=True)
class ImageBudget:
    """Route limits. ``None`` disables that step."""

    max_dimension: int | None
    reencode_min_bytes: int | None
    max_request_bytes: int | None
    low_water_request_bytes: int | None = None
    max_images: int | None = None
    max_image_bytes: int | None = None
    url_image_slots: int = 0
    max_url_images: int | None = None
    # A 413 retry aims for a smaller body without knowing the provider's actual limit.
    soft_request_limit: bool = False


@dataclass(slots=True)
class ImageFitReport:
    """Final outcomes in input-slot order, without inline data or remote references."""

    images: int = 0
    resized: int = 0
    reencoded: int = 0
    omitted: int = 0
    request_bytes_before: int = 0
    request_bytes_after: int = 0
    decisions: list[dict[str, object]] = field(default_factory=list)
    # Best-effort wire projection, including anticipated URL uploads. None if disabled.
    over_budget: bool | None = None
    upload_fallback: bool = False
    max_images: int | None = None
    # When mapping is uncertain, preserve independently observed input and wire slots.
    uncorrelated: dict[str, list[dict[str, object]]] | None = None

    @property
    def images_after(self) -> int:
        if self.uncorrelated is not None:
            return len(self.uncorrelated["wire"])
        return self.images - self.omitted

    @property
    def dimensions(self) -> list[str]:
        return [
            f"{d['width']}x{d['height']}->{d['output_width']}x{d['output_height']}"
            for d in self.decisions
            if d["action"] == "resized" and "width" in d and "output_width" in d
        ]

    @property
    def changed(self) -> bool:
        return bool(self.resized or self.reencoded or self.omitted)


@dataclass(frozen=True, slots=True)
class _CacheKey:
    digest: str
    mime: str
    max_dimension: int | None
    reencode_min_bytes: int | None
    max_image_bytes: int | None


@dataclass(frozen=True, slots=True)
class _NormalizedImage:
    mime: str
    b64: str
    size_bytes: int | None = None
    dimensions: tuple[int, int] | None = None
    action: Literal["unchanged", "resized", "reencoded"] = "unchanged"
    reason: str | None = None
    output_size_bytes: int | None = None
    output_dimensions: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class _ImagePath:
    item_index: int
    slot_key: str
    part_index: int
    nested_key: str | None = None
    nested_index: int | None = None

    def position(self) -> list[int | str]:
        """JSON array path relative to the request's messages/input list."""
        position: list[int | str] = [self.item_index, self.slot_key, self.part_index]
        if self.nested_key is not None and self.nested_index is not None:
            position.extend((self.nested_key, self.nested_index))
        return position


@dataclass(slots=True)
class _ImageSlot:
    path: _ImagePath
    block: dict[str, Any]
    digest: str
    source_kind: Literal["inline", "url", "file"]
    mime: str | None = None
    b64: str | None = None
    orig_index: int = 0

    def observation(self) -> dict[str, object]:
        """Describe this unmodified wire image without exposing its payload or reference."""
        decision = _image_decision(self, None, None, include_digests=True)
        decision.update(wire_slot=self.orig_index, wire_position=self.path.position())
        return decision


class RequestImageFitter:
    """Deterministic image normalizer and batch-evicting budget fitter."""

    def __init__(self, wire_format: WireImageFormat = "chat_completions") -> None:
        self._wire_format: WireImageFormat = wire_format
        self._cache: OrderedDict[_CacheKey, _NormalizedImage] = OrderedDict()
        self._evicted_prefix: tuple[str, ...] = ()
        self._evicted_nonprefix: tuple[int, ...] = ()
        self._last_input_digests: tuple[str, ...] = ()
        self._last_kept_orig_indices: tuple[int, ...] = ()

    def reset_watermark(self) -> None:
        """Clear batch-eviction history (for example after ``/clear``)."""
        self._evicted_prefix = ()
        self._evicted_nonprefix = ()
        self._last_input_digests = ()
        self._last_kept_orig_indices = ()

    def _remember_evictions(self, omitted: set[int]) -> None:
        prefix_end = next(
            (index for index in range(len(self._last_input_digests)) if index not in omitted),
            len(self._last_input_digests),
        )
        self._evicted_prefix = self._last_input_digests[:prefix_end]
        self._evicted_nonprefix = tuple(sorted(index for index in omitted if index >= prefix_end))

    def record_retry(self, report: ImageFitReport) -> None:
        """Persist leading retry omissions, but track all actual survivors for later retries."""
        if len(report.decisions) != len(self._last_kept_orig_indices):
            return  # This report does not describe the preceding fitted request.
        remembered = set(range(len(self._evicted_prefix))) | set(self._evicted_nonprefix)
        kept: list[int] = []
        for index, decision in zip(self._last_kept_orig_indices, report.decisions, strict=True):
            if decision["action"] != "omitted":
                kept.append(index)
            elif not kept:
                remembered.add(index)
        self._remember_evictions(remembered)
        self._last_kept_orig_indices = tuple(kept)

    def fit(
        self,
        arguments: dict[str, Any],
        budget: ImageBudget,
        *,
        update_watermark: bool = True,
    ) -> tuple[dict[str, Any], ImageFitReport]:
        # Mixed byte/count budgets (Copilot) keep their existing notices and trace shape.
        report = ImageFitReport(
            max_images=budget.max_images if budget.max_request_bytes is None else None
        )
        list_key = "input" if self._wire_format == "responses" else "messages"
        items = arguments.get(list_key)
        if not isinstance(items, list) or not (slots := image_slots(items, self._wire_format)):
            if update_watermark:
                self.reset_watermark()
            return arguments, report

        report.images = len(slots)
        report.request_bytes_before = request_bytes(arguments)

        all_digests = tuple(f"{slot.source_kind}:{slot.mime}:{slot.digest}" for slot in slots)
        omitted: dict[int, str] = {}
        if update_watermark:
            if all_digests[: len(self._last_input_digests)] == self._last_input_digests:
                omitted.update(dict.fromkeys(range(len(self._evicted_prefix)), "watermark"))
                omitted.update(dict.fromkeys(self._evicted_nonprefix, "watermark"))
            else:
                self.reset_watermark()

        surviving = [slot for slot in slots if slot.orig_index not in omitted]
        count_omitted = 0
        if budget.max_images is not None:
            count_omitted = max(0, len(surviving) - budget.max_images)
            omitted.update((slot.orig_index, "image_count") for slot in surviving[:count_omitted])
            surviving = surviving[count_omitted:]

        if budget.max_url_images is not None:
            urls = [slot for slot in surviving if slot.source_kind == "url"]
            excess_urls = max(0, len(urls) - budget.max_url_images)
            omitted.update((slot.orig_index, "url_count") for slot in urls[:excess_urls])
            surviving = [slot for slot in surviving if slot.orig_index not in omitted]

        replacements = {}
        for index, reason in omitted.items():
            text = IMAGE_OMITTED_PLACEHOLDER
            if reason == "image_count" and report.max_images is not None:
                text = _count_notice(index, report.max_images)
            replacements[index] = _build_placeholder(self._wire_format, slots[index].block, text)
        normalized: dict[int, _NormalizedImage] = {}
        for slot in surviving:
            if slot.mime is not None and slot.b64 is not None:
                norm = self._normalize(slot.digest, slot.mime, slot.b64, budget)
                if norm is not None:
                    normalized[slot.orig_index] = norm
                    if norm.action != "unchanged":
                        replacements[slot.orig_index] = _build_inline_block(
                            self._wire_format, slot.block, norm.mime, norm.b64
                        )

        raw_size = report.request_bytes_before + sum(
            request_bytes(block) - request_bytes(slots[index].block)
            for index, block in replacements.items()
        )
        limit = budget.max_request_bytes
        byte_omitted = 0
        if limit is not None:
            raw_size, report.over_budget = self._fit_bytes(
                surviving, budget, limit, raw_size, replacements, omitted
            )
            byte_omitted = sum(reason == "request_bytes" for reason in omitted.values())

        include_digests = trace.enabled()
        wire_index = 0
        for slot in slots:
            idx = slot.orig_index
            norm = normalized.get(idx)
            decision = _image_decision(slot, norm, omitted.get(idx), include_digests)
            report.decisions.append(decision)
            if include_digests:
                if idx in omitted:
                    decision["placeholder"] = slot.path.position()
                else:
                    decision.update(wire_slot=wire_index, wire_position=slot.path.position())
                    wire_index += 1
            if decision["action"] == "omitted":
                report.omitted += 1
            elif decision["action"] == "resized":
                report.resized += 1
            elif decision["action"] == "reencoded":
                report.reencoded += 1

        if update_watermark:
            self._last_input_digests = all_digests
            if budget.low_water_request_bytes is not None and (count_omitted or byte_omitted):
                self._remember_evictions(set(omitted))
            self._last_kept_orig_indices = tuple(
                slot.orig_index for slot in surviving if slot.orig_index not in omitted
            )

        report.request_bytes_after = raw_size
        if not replacements:
            return arguments, report
        new_items = list(items)
        for index, block in replacements.items():
            _replace_at(new_items, slots[index].path, block)
        return {**arguments, list_key: new_items}, report

    def _fit_bytes(
        self,
        surviving: list[_ImageSlot],
        budget: ImageBudget,
        limit: int,
        raw_size: int,
        replacements: dict[int, dict[str, Any]],
        omitted: dict[int, str],
    ) -> tuple[int, bool]:
        if not budget.url_image_slots and raw_size <= limit:
            return raw_size, False
        wire_sizes = {
            slot.orig_index: request_bytes(replacements.get(slot.orig_index, slot.block))
            for slot in surviving
        }
        existing_urls = sum(slot.source_kind == "url" for slot in surviving)
        inline_savings = {
            slot.orig_index: max(0, wire_sizes[slot.orig_index] - _URL_WIRE_ALLOWANCE)
            for slot in surviving
            if slot.source_kind == "inline" and budget.url_image_slots > 0
        }

        def upload_savings(urls: int, exclude: int | None = None) -> int:
            if not inline_savings:
                return 0
            free = max(0, budget.url_image_slots - urls)
            return sum(
                islice((size for index, size in inline_savings.items() if index != exclude), free)
            )

        projected = raw_size - upload_savings(existing_urls)
        if projected <= limit:
            return raw_size, False

        target = (
            min(limit, budget.low_water_request_bytes)
            if budget.low_water_request_bytes is not None
            else limit
        )
        for order, slot in enumerate(surviving):
            if projected <= target:
                break
            newest = order == len(surviving) - 1
            if newest and projected <= limit:
                break  # Prefer to keep the newest image to reaching the low-water target.
            index = slot.orig_index
            placeholder = _build_placeholder(self._wire_format, slot.block)
            saving = wire_sizes[index] - request_bytes(placeholder)
            # A short URL can free a slot for an upload even if its placeholder grows the raw request.
            next_urls = existing_urls - (slot.source_kind == "url")
            next_projected = raw_size - saving - upload_savings(next_urls, exclude=index)
            if next_projected >= projected:
                continue  # E.g. a cached inline block projected to upload for less than its placeholder.
            if (
                newest
                and not budget.soft_request_limit
                and next_projected > limit
                and all(prior.orig_index in omitted for prior in surviving[:-1])
            ):
                break  # Don't drop the final image if that still cannot make the request fit.
            replacements[index] = placeholder
            omitted[index] = "request_bytes"
            inline_savings.pop(index, None)
            existing_urls = next_urls
            raw_size -= saving
            projected = next_projected

        return raw_size, projected > limit

    def _normalize(
        self,
        digest: str,
        mime: str,
        b64: str,
        budget: ImageBudget,
    ) -> _NormalizedImage | None:
        if (
            budget.max_dimension is None
            and budget.reencode_min_bytes is None
            and budget.max_image_bytes is None
        ):
            return None
        key = _CacheKey(
            digest=digest,
            mime=mime,
            max_dimension=budget.max_dimension,
            reencode_min_bytes=budget.reencode_min_bytes,
            max_image_bytes=budget.max_image_bytes,
        )
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        result = _normalize_image_data(mime, b64, budget)
        self._cache[key] = result
        if len(self._cache) > _CACHE_MAX_ENTRIES:
            self._cache.popitem(last=False)
        return result


class ChatRequestImageFitter(RequestImageFitter):
    """Fit Chat Completions ``messages[*].content[*]`` ``image_url`` blocks."""

    def __init__(self) -> None:
        super().__init__("chat_completions")


class MessagesRequestImageFitter(RequestImageFitter):
    """Fit Anthropic/Copilot Messages ``image`` blocks (including ``tool_result``)."""

    def __init__(self) -> None:
        super().__init__("messages")


class ResponsesRequestImageFitter(RequestImageFitter):
    """Fit OpenAI/Copilot Responses ``input_image`` blocks."""

    def __init__(self) -> None:
        super().__init__("responses")


def has_responses_images(items: list[Any]) -> bool:
    """Return whether ``items`` carries any ``input_image`` payload."""
    return bool(image_slots(items, "responses"))


def image_slots(items: list[Any], wire_format: WireImageFormat) -> list[_ImageSlot]:
    """Enumerate supported wire image blocks in request order."""
    slots: list[_ImageSlot] = []
    for item_idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        keys = ("content", "output") if wire_format == "responses" else ("content",)
        for key in keys:
            parts = item.get(key)
            if not isinstance(parts, list):
                continue
            for part_idx, part in enumerate(parts):
                if not isinstance(part, dict):
                    continue
                path = _ImagePath(item_idx, key, part_idx)
                slot = _image_slot(part, path, wire_format)
                if slot is not None:
                    slots.append(slot)
                elif wire_format == "messages" and part.get("type") == "tool_result":
                    for nested_key in ("content", "output"):
                        nested = part.get(nested_key)
                        if not isinstance(nested, list):
                            continue
                        for nested_idx, inner in enumerate(nested):
                            if not isinstance(inner, dict):
                                continue
                            slot = _image_slot(
                                inner,
                                _ImagePath(item_idx, key, part_idx, nested_key, nested_idx),
                                wire_format,
                            )
                            if slot is not None:
                                slots.append(slot)
    for idx, slot in enumerate(slots):
        slot.orig_index = idx
    return slots


def _image_slot(
    part: dict[str, Any], path: _ImagePath, wire_format: WireImageFormat
) -> _ImageSlot | None:
    part_type = part.get("type")
    if wire_format == "messages" and part_type == "image":
        source = part.get("source")
        if not isinstance(source, dict):
            return None
        source_type = source.get("type")
        if source_type == "base64":
            mime, data = source.get("media_type"), source.get("data")
            if isinstance(mime, str) and isinstance(data, str):
                return _ImageSlot(path, part, _sha256_str(data), "inline", mime, data)
        if source_type == "file" and isinstance(file_id := source.get("file_id"), str):
            return _ImageSlot(path, part, _sha256_str(file_id), "file")
        if source_type == "url" and isinstance(url := source.get("url"), str):
            return _ImageSlot(path, part, _sha256_str(url), "url")
        return None

    if wire_format == "responses" and part_type == "input_image":
        url = part.get("image_url")
        if not isinstance(url, str) and isinstance(file_id := part.get("file_id"), str):
            return _ImageSlot(path, part, _sha256_str(file_id), "file")
    elif wire_format == "chat_completions" and part_type == "image_url":
        image_url = part.get("image_url")
        url = image_url.get("url") if isinstance(image_url, dict) else None
    else:
        return None
    if not isinstance(url, str):
        return None
    if parsed := _parse_data_url(url):
        mime, b64 = parsed
        return _ImageSlot(path, part, _sha256_str(b64), "inline", mime, b64)
    return _ImageSlot(path, part, _sha256_str(url), "url")


def _replace_at(items: list[Any], path: _ImagePath, new_block: dict[str, Any]) -> None:
    item = dict(items[path.item_index])
    outer = list(item[path.slot_key])
    if path.nested_key is None or path.nested_index is None:
        outer[path.part_index] = new_block
    else:
        parent = dict(outer[path.part_index])
        inner = list(parent[path.nested_key])
        inner[path.nested_index] = new_block
        parent[path.nested_key] = inner
        outer[path.part_index] = parent
    item[path.slot_key] = outer
    items[path.item_index] = item


def _build_inline_block(
    wire_format: WireImageFormat,
    original_block: dict[str, Any],
    mime: str,
    b64: str,
) -> dict[str, Any]:
    if wire_format == "messages":
        source = original_block.get("source")
        base_source = dict(source) if isinstance(source, dict) else {"type": "base64"}
        return {
            **original_block,
            "source": {**base_source, "type": "base64", "media_type": mime, "data": b64},
        }
    data_url = f"data:{mime};base64,{b64}"
    if wire_format == "responses":
        return {**original_block, "image_url": data_url}
    image_url = original_block.get("image_url")
    base_url_obj = dict(image_url) if isinstance(image_url, dict) else {}
    return {**original_block, "image_url": {**base_url_obj, "url": data_url}}


def _count_notice(index: int, limit: int) -> str:
    # Prompt-relative ordinals stay stable as new frames are appended.
    return (
        f"[Image {index + 1} omitted from this prompt (image limit: {limit}). "
        f"Re-attach at most {limit} per turn if needed.]"
    )


def _build_placeholder(
    wire_format: WireImageFormat,
    original_block: dict[str, Any],
    text: str = IMAGE_OMITTED_PLACEHOLDER,
) -> dict[str, Any]:
    if wire_format == "responses":
        return {"type": "input_text", "text": text}
    placeholder: dict[str, Any] = {"type": "text", "text": text}
    if wire_format == "messages" and "cache_control" in original_block:
        placeholder["cache_control"] = original_block["cache_control"]
    return placeholder


def _sha256_str(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _image_decision(
    slot: _ImageSlot,
    norm: _NormalizedImage | None,
    omit_reason: str | None,
    include_digests: bool,
) -> dict[str, object]:
    action = "omitted" if omit_reason else norm.action if norm else "unchanged"
    decision: dict[str, object] = {
        "slot": slot.orig_index,
        "source_kind": slot.source_kind,
        "action": action,
    }
    if reason := omit_reason or (norm.reason if norm else None):
        decision["reason"] = reason
    if slot.mime and re.fullmatch(r"image/[a-zA-Z0-9][a-zA-Z0-9.+_-]*", slot.mime):
        decision["mime_type"] = slot.mime
    size = norm.size_bytes if norm else None
    dimensions = norm.dimensions if norm else None
    if include_digests:
        from fast_agent.llm.usage_tracking import current_inference

        request = current_inference()
        include_digests = not (request and request.withhold_media)
    if include_digests and slot.b64 is not None:
        try:
            raw = base64.b64decode(slot.b64, validate=True)
        except (ValueError, binascii.Error):
            pass
        else:
            decision["sha256"] = hashlib.sha256(raw).hexdigest()
            size = len(raw)
            if dimensions is None:
                try:
                    with Image.open(io.BytesIO(raw)) as opened:
                        dimensions = opened.size
                except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
                    pass
    if size is not None:
        decision["size_bytes"] = size
    if dimensions is not None:
        decision["width"], decision["height"] = dimensions
    if norm is not None and action in ("resized", "reencoded"):
        decision["output_mime_type"] = norm.mime
        if norm.output_size_bytes is not None:
            decision["output_size_bytes"] = norm.output_size_bytes
        if norm.output_dimensions is not None:
            decision["output_width"], decision["output_height"] = norm.output_dimensions
        if include_digests:
            decision["output_sha256"] = hashlib.sha256(base64.b64decode(norm.b64)).hexdigest()
    elif action == "unchanged" and "sha256" in decision:
        for key in IMAGE_DESCRIPTOR_FIELDS:
            if key in decision:
                decision[f"output_{key}"] = decision[key]
    return decision


def _normalize_image_data(mime: str, b64: str, budget: ImageBudget) -> _NormalizedImage:
    try:
        raw = base64.b64decode(b64, validate=True)
    except (ValueError, binascii.Error):
        return _NormalizedImage(mime, b64, reason="invalid_base64")

    original = None
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            original = opened.size
            too_large = budget.max_dimension is not None and max(original) > budget.max_dimension
            over_cap = budget.max_image_bytes is not None and len(raw) > budget.max_image_bytes
            heavy = budget.reencode_min_bytes is not None and len(raw) > budget.reencode_min_bytes
            if not too_large and not over_cap and not heavy:
                return _NormalizedImage(mime, b64, len(raw), original)
            if _is_animated(opened):
                return _NormalizedImage(mime, b64, len(raw), original, reason="animated")

            image_format = opened.format or "PNG"
            image = ImageOps.exif_transpose(opened)
            resized = False
            if budget.max_dimension is not None and max(image.size) > budget.max_dimension:
                image.thumbnail(
                    (budget.max_dimension, budget.max_dimension), Image.Resampling.LANCZOS
                )
                resized = True
            candidates = _encode_candidates(image, image_format)
            out_mime, encoded = min(candidates, key=lambda candidate: len(candidate[1]))
            while (
                budget.max_image_bytes is not None
                and len(encoded) > budget.max_image_bytes
                and max(image.size) > 64
            ):
                next_side = max(64, int(max(image.size) * 0.75))
                image.thumbnail((next_side, next_side), Image.Resampling.LANCZOS)
                resized = True
                candidates = _encode_candidates(image, image_format)
                out_mime, encoded = min(candidates, key=lambda candidate: len(candidate[1]))
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return _NormalizedImage(mime, b64, len(raw), original, reason="unreadable_image")

    if not resized and len(encoded) >= len(raw):
        return _NormalizedImage(mime, b64, len(raw), original)
    reason = (
        "max_dimension" if too_large else "max_image_bytes" if over_cap else "reencode_min_bytes"
    )
    return _NormalizedImage(
        mime=out_mime,
        b64=base64.b64encode(encoded).decode("ascii"),
        size_bytes=len(raw),
        dimensions=original,
        action="resized" if resized else "reencoded",
        reason=reason,
        output_size_bytes=len(encoded),
        output_dimensions=image.size,
    )


def _encode_candidates(image: Image.Image, image_format: str) -> list[tuple[str, bytes]]:
    candidates: list[tuple[str, bytes]] = []
    keep_mime = _KEEP_FORMATS.get(image_format)
    if keep_mime is not None:
        output = io.BytesIO()
        image.save(output, format=image_format, optimize=True)
        candidates.append((keep_mime, output.getvalue()))
    if not _has_transparency(image):
        output = io.BytesIO()
        image.convert("RGB").save(output, format="JPEG", quality=_JPEG_QUALITY, optimize=True)
        candidates.append(("image/jpeg", output.getvalue()))
    if not candidates:
        output = io.BytesIO()
        image.save(output, format="PNG", optimize=True)
        candidates.append(("image/png", output.getvalue()))
    return candidates


def _is_animated(image: Image.Image) -> bool:
    try:
        image.seek(1)
    except EOFError:
        return False
    finally:
        image.seek(0)
    return True


def _has_transparency(image: Image.Image) -> bool:
    if image.mode in ("RGBA", "LA", "PA"):
        alpha = image.getchannel("A").getextrema()
        return isinstance(alpha, tuple) and isinstance(alpha[0], (int, float)) and alpha[0] != 255
    return "transparency" in image.info


def _parse_data_url(url: str) -> tuple[str, str] | None:
    if not url.startswith("data:"):
        return None
    header, sep, b64 = url.partition(",")
    if not sep or not header.endswith(";base64"):
        return None
    mime = header.removeprefix("data:").split(";", 1)[0].strip().lower() or "image/png"
    if not mime.startswith("image/"):
        return None
    return mime, b64


def request_bytes(arguments: Any) -> int:
    """Compact UTF-8 JSON byte length, matching what httpx serializes."""
    return len(json.dumps(arguments, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
