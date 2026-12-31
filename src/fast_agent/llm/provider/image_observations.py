"""Reconcile request-local image decisions across upload, fallback and retry passes."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import fast_agent.trace as trace
from fast_agent.llm.provider.request_images import (
    IMAGE_DESCRIPTOR_FIELDS,
    ImageFitReport,
    image_slots,
    request_bytes,
)

if TYPE_CHECKING:
    from fast_agent.llm.provider.request_images import (
        ImageBudget,
        RequestImageFitter,
        WireImageFormat,
        _ImageSlot,
    )


def _input_rows(report: ImageFitReport) -> list[dict[str, object]]:
    if report.uncorrelated is not None:
        return report.uncorrelated["input"]
    return [
        {key: d[key] for key in ("slot", "source_kind", *IMAGE_DESCRIPTOR_FIELDS) if key in d}
        for d in report.decisions
    ]


def _wire_rows(report: ImageFitReport) -> list[dict[str, object]]:
    if report.uncorrelated is not None:
        return report.uncorrelated["wire"]
    rows: list[dict[str, object]] = []
    for decision in report.decisions:
        if decision["action"] == "omitted":
            continue
        row = {
            "wire_slot": len(rows),
            "source_kind": decision.get("delivery", decision["source_kind"]),
        }
        if "wire_position" in decision:
            row["wire_position"] = decision["wire_position"]
        row.update(
            {
                key: decision[f"output_{key}"]
                for key in IMAGE_DESCRIPTOR_FIELDS
                if f"output_{key}" in decision
            }
        )
        rows.append(row)
    return rows


def _uncorrelated(
    report: ImageFitReport, wire: list[dict[str, object]]
) -> dict[str, list[dict[str, object]]]:
    return {"input": _input_rows(report), "wire": wire}


def _observe_wire(slots: list[_ImageSlot]) -> list[dict[str, object]]:
    return [
        {
            key: value
            for key, value in slot.observation().items()
            if key not in ("slot", "action") and not key.startswith("output_")
        }
        for slot in slots
    ]


def combine_image_fits(first: ImageFitReport, later: ImageFitReport) -> ImageFitReport:
    """Compose passes over the same wire list, without guessing after a cardinality change."""
    decisions = [dict(d) for d in first.decisions]
    survivors = [d for d in decisions if d["action"] != "omitted"]
    uncorrelated = None
    if (
        first.uncorrelated is not None
        or later.uncorrelated is not None
        or len(survivors) != len(later.decisions)
        or any(
            prior.get("wire_position") != current.get("wire_position", current.get("placeholder"))
            for prior, current in zip(survivors, later.decisions, strict=True)
        )
    ):
        uncorrelated = _uncorrelated(first, _wire_rows(later))
        decisions = []
    else:
        for original, current in zip(survivors, later.decisions, strict=True):
            if current["action"] == "omitted":
                for key in list(original):
                    if key.startswith("output_") or key in (
                        "delivery",
                        "wire_slot",
                        "wire_position",
                    ):
                        del original[key]
                original.update(action="omitted", reason=current["reason"])
                if "placeholder" in current:
                    original["placeholder"] = current["placeholder"]
            else:
                if current["action"] == "resized" or (
                    current["action"] == "reencoded" and original["action"] != "resized"
                ):
                    original.update(action=current["action"], reason=current["reason"])
                for key, value in current.items():
                    if key.startswith("output_") or key in (
                        "delivery",
                        "wire_slot",
                        "wire_position",
                    ):
                        original[key] = value

    return replace(
        first,
        decisions=decisions,
        uncorrelated=uncorrelated,
        resized=first.resized if uncorrelated else sum(d["action"] == "resized" for d in decisions),
        reencoded=first.reencoded
        if uncorrelated
        else sum(d["action"] == "reencoded" for d in decisions),
        omitted=first.omitted + later.omitted,
        upload_fallback=later.upload_fallback,
        request_bytes_after=later.request_bytes_after,
        over_budget=later.over_budget,
    )


def _record_output(decision: dict[str, object], result: _ImageSlot) -> None:
    if result.source_kind != decision["source_kind"]:
        decision["delivery"] = result.source_kind
    decision.update(wire_slot=result.orig_index, wire_position=result.path.position())
    if result.source_kind != "inline":
        return  # Retain any last-observable bytes prepared for upload.
    output = result.observation()
    if output.get("sha256") == decision.get("output_sha256") and output.get(
        "mime_type"
    ) == decision.get("output_mime_type"):
        return
    for key in IMAGE_DESCRIPTOR_FIELDS:
        decision.pop(f"output_{key}", None)
        if key in output:
            decision[f"output_{key}"] = output[key]
    if "sha256" in output and "sha256" in decision and output["sha256"] != decision["sha256"]:
        resized = (output.get("width"), output.get("height")) != (
            decision.get("width"),
            decision.get("height"),
        )
        decision.update(action="resized" if resized else "reencoded", reason="provider_limit")


def finish_image_uploads(
    payload: dict[str, Any],
    report: ImageFitReport,
    fitter: RequestImageFitter,
    budget: ImageBudget,
    wire_format: WireImageFormat,
) -> tuple[dict[str, Any], ImageFitReport]:
    """Recheck actual attachments, without making a transient upload failure permanent."""
    if not report.images:
        return payload, report
    if trace.enabled():
        key = "input" if wire_format == "responses" else "messages"
        kept = [d for d in report.decisions if d["action"] != "omitted"]
        slots = image_slots(payload[key], wire_format)
        if report.uncorrelated is not None or [d.get("wire_position") for d in kept] != [
            slot.path.position() for slot in slots
        ]:
            report.uncorrelated = _uncorrelated(report, _observe_wire(slots))
        else:
            for decision, slot in zip(kept, slots, strict=True):
                if slot.source_kind != "inline" and decision["source_kind"] == "inline":
                    decision["delivery"] = slot.source_kind
                    if wire_format == "messages":
                        # Copilot can resize between fitting and the URL substitution.
                        # Without an upload observation these are fit bytes, not upload bytes.
                        decision["output_scope"] = "fit"
                elif wire_format == "messages" and slot.source_kind == "inline":
                    # Failed or skipped Copilot uploads can leave a resized inline block.
                    _record_output(decision, slot)
            report.resized = sum(d["action"] == "resized" for d in report.decisions)
            report.reencoded = sum(d["action"] == "reencoded" for d in report.decisions)

    report.request_bytes_after = request_bytes(payload)
    if budget.max_request_bytes is not None:
        report.over_budget = report.request_bytes_after > budget.max_request_bytes
    if report.over_budget and report.images > report.omitted:
        # The first pass already normalized every image. Do not recompress JPEGs.
        payload, fallback = fitter.fit(
            payload,
            replace(
                budget,
                url_image_slots=0,
                max_dimension=None,
                reencode_min_bytes=None,
                max_image_bytes=None,
            ),
            update_watermark=False,
        )
        report = combine_image_fits(report, fallback)
        report.upload_fallback = True
    return payload, report


def align_responses_fit(
    report: ImageFitReport,
    fitted: list[dict[str, Any]],
    prepared: list[dict[str, Any]],
) -> ImageFitReport:
    """Move fit coordinates into the full request before any WebSocket prefix removal."""
    if not trace.enabled() or fitted is prepared:
        return report
    offset = len(prepared) - len(fitted)
    # Responses can prepend developer instructions and Codex tool definitions.
    # Require the actual fitted items, not merely matching bytes or list lengths.
    if (
        offset < 0
        or any(item is not prepared[offset + i] for i, item in enumerate(fitted))
        or image_slots(prepared[:offset], "responses")
    ):
        wire = _observe_wire(image_slots(prepared, "responses"))
        return replace(report, decisions=[], uncorrelated=_uncorrelated(report, wire))
    if not offset:
        return report
    decisions = [dict(d) for d in report.decisions]
    for decision in decisions:
        for key in ("wire_position", "placeholder"):
            if isinstance(position := decision.get(key), list):
                decision[key] = [position[0] + offset, *position[1:]]
    return replace(report, decisions=decisions)


def responses_image_rewrites(
    original: list[dict[str, Any]], prepared: list[dict[str, Any]]
) -> ImageFitReport | None:
    """Describe non-budget rewrites (e.g. DeepSeek resizing or xAI uploads) by occurrence."""
    if not trace.enabled():
        return None
    before = image_slots(original, "responses")
    after = image_slots(prepared, "responses")
    if not before and not after:
        return None
    report = ImageFitReport(images=len(before), decisions=[slot.observation() for slot in before])
    # Known converters can substitute individual blocks. A shifted path or a reused block
    # in another slot is not evidence of an in-place change.
    original_positions = {id(slot.block): slot.path for slot in before}
    if len(before) != len(after) or any(
        source.path != result.path
        or original_positions.get(id(result.block), result.path) != result.path
        and result.block is not source.block
        for source, result in zip(before, after, strict=True)
    ):
        report.uncorrelated = _uncorrelated(report, _observe_wire(after))
        report.decisions = []
        return report

    for decision, source, result in zip(report.decisions, before, after, strict=True):
        if (source.source_kind, source.mime, source.b64) != (
            result.source_kind,
            result.mime,
            result.b64,
        ):
            _record_output(decision, result)
        report.resized += decision["action"] == "resized"
        report.reencoded += decision["action"] == "reencoded"
    return report


def observe_unchanged_images(items: list[Any], wire_format: WireImageFormat) -> ImageFitReport:
    """Observe an already prepared request without running the fitter or serializing it."""
    slots = image_slots(items, wire_format)
    return ImageFitReport(images=len(slots), decisions=[slot.observation() for slot in slots])


def prepared_image_evidence(
    report: ImageFitReport,
    *,
    transmitted: list[_ImageSlot] | None = None,
    skipped_items: int = 0,
) -> dict[str, object]:
    """Project prepared decisions onto a full request or its known transmitted suffix."""
    if report.uncorrelated is not None:
        wire = _observe_wire(transmitted) if transmitted is not None else _wire_rows(report)
        return {"coverage": "partial", "decisions": [], "uncorrelated": _uncorrelated(report, wire)}

    decisions = []
    coverage = "complete"
    wire_positions: list[object] = []
    for original in report.decisions:
        decision = dict(original)
        if transmitted is not None:
            for key in ("wire_position", "placeholder"):
                if isinstance(position := decision.get(key), list):
                    if position[0] < skipped_items:
                        del decision[key]
                        if key == "placeholder":
                            decision["prepared_placeholder"] = position
                        else:
                            decision.pop("wire_slot", None)
                            if "delivery" in decision:
                                decision["prepared_delivery"] = decision["delivery"]
                            decision["delivery"] = "prior_context"
                    else:
                        decision[key] = [position[0] - skipped_items, *position[1:]]
                        if key == "wire_position":
                            decision["wire_slot"] = len(wire_positions)
                            wire_positions.append(decision[key])
        output_key = "after"
        if decision.get("output_scope") == "fit":
            coverage = "partial"
            output_key = "fit_output"
        for key, prefix in (("before", ""), (output_key, "output_")):
            if descriptor := _descriptor(decision, prefix):
                decision[key] = descriptor
        decisions.append(decision)

    if transmitted is not None and wire_positions != [slot.path.position() for slot in transmitted]:
        return {
            "coverage": "partial",
            "decisions": [],
            "uncorrelated": _uncorrelated(report, _observe_wire(transmitted)),
        }
    return {"coverage": coverage, "decisions": decisions}


def _descriptor(decision: dict[str, object], prefix: str) -> dict[str, object] | None:
    digest = decision.get(f"{prefix}sha256")
    mime = decision.get(f"{prefix}mime_type")
    if digest is None or mime is None:
        return None
    dimensions = {
        key: decision[f"{prefix}{key}"]
        for key in ("width", "height")
        if f"{prefix}{key}" in decision
    }
    return {
        "source": {
            "digest": f"urn:sha256:{digest}",
            "media_type": mime,
            "size_bytes": decision[f"{prefix}size_bytes"],
        },
        "retention": "digest_only",
        **dimensions,
    }
