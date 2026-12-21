"""Reconcile request-local image decisions across upload, fallback and retry passes."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import fast_agent.trace as trace
from fast_agent.llm.provider.request_images import ImageFitReport, image_slots, request_bytes

if TYPE_CHECKING:
    from fast_agent.llm.provider.request_images import (
        ImageBudget,
        RequestImageFitter,
        WireImageFormat,
    )


def combine_image_fits(first: ImageFitReport, later: ImageFitReport) -> ImageFitReport:
    """A second, omission-only pass sees just the survivors, not the original indices."""
    decisions = [dict(d) for d in first.decisions]
    survivors = (d for d in decisions if d["action"] != "omitted")
    for original, current in zip(survivors, later.decisions, strict=True):
        if current["action"] == "omitted":
            for key in list(original):
                if key.startswith("output_") or key == "delivery":
                    del original[key]
            original.update(action="omitted", reason=current["reason"])
        elif "delivery" in current:
            original["delivery"] = current["delivery"]

    return replace(
        first,
        decisions=decisions,
        resized=sum(d["action"] == "resized" for d in decisions),
        reencoded=sum(d["action"] == "reencoded" for d in decisions),
        omitted=first.omitted + later.omitted,
        upload_fallback=later.upload_fallback,
        request_bytes_after=later.request_bytes_after,
        over_budget=later.over_budget,
    )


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
        if len(kept) == len(slots):
            for decision, slot in zip(kept, slots, strict=True):
                if decision["source_kind"] == "inline" and slot.source_kind == "url":
                    decision["delivery"] = "url"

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


def responses_image_rewrites(
    original: list[dict[str, Any]], prepared: list[dict[str, Any]]
) -> ImageFitReport | None:
    """Describe non-budget rewrites (e.g. DeepSeek resizing or xAI uploads) by occurrence."""
    if not trace.enabled():
        return None
    before = image_slots(original, "responses")
    if not before:
        return None
    after = image_slots(prepared, "responses")
    if len(before) != len(after):
        return None  # Cannot infer occurrence identity if a converter changed cardinality.
    report = ImageFitReport(images=len(before))
    for source, result in zip(before, after, strict=True):
        decision = source.observation()
        if source.source_kind != result.source_kind:
            decision["delivery"] = result.source_kind
        if result.b64 and source.b64 != result.b64:
            output = result.observation()
            for key in ("sha256", "mime_type", "size_bytes", "width", "height"):
                if key in output:
                    decision[f"output_{key}"] = output[key]
            if source.b64:
                if output.get("width") != decision.get("width") or output.get(
                    "height"
                ) != decision.get("height"):
                    decision.update(action="resized", reason="provider_limit")
                    report.resized += 1
                else:
                    decision.update(action="reencoded", reason="provider_limit")
                    report.reencoded += 1
        report.decisions.append(decision)
    return report
