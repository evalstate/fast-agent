"""Shared apply loop for updating managed marketplace installs (skills, plugins, card packs)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast

from fast_agent.marketplace.update_status import (
    SKIPPED_DIRTY_DETAIL,
    format_applied_update_detail,
    is_update_applicable,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from fast_agent.marketplace.git_sources import SourceHeadCache, SourcePathCache


class _ManagedSource(Protocol):
    @property
    def installed_revision(self) -> str: ...

    @property
    def content_fingerprint(self) -> str: ...


class _ManagedUpdate(Protocol):
    @property
    def status(self) -> Any: ...

    @property
    def managed_source(self) -> Any: ...


UpdateT = TypeVar("UpdateT", bound=_ManagedUpdate)


def apply_source_updates(
    updates: Sequence[UpdateT],
    *,
    force: bool,
    evaluate: Callable[[UpdateT, SourceHeadCache, SourcePathCache], UpdateT],
    fingerprint: Callable[[UpdateT, Any], str],
    install: Callable[[UpdateT, Any], Mapping[str, Any]],
    error_statuses: Sequence[tuple[type[BaseException], str]] = (),
) -> list[UpdateT]:
    """Re-evaluate and apply each selected update.

    ``install`` returns field overrides for the ``updated`` record (typically the new
    ``managed_source`` and ``available_revision``). Install exceptions map to the first
    matching ``error_statuses`` entry, falling back to ``source_unreachable``.
    """
    head_cache: SourceHeadCache = {}
    path_cache: SourcePathCache = {}
    results: list[UpdateT] = []
    for update in updates:
        refreshed = evaluate(update, head_cache, path_cache)
        source: _ManagedSource | None = refreshed.managed_source
        if not is_update_applicable(refreshed.status):
            results.append(refreshed)
            continue
        if source is None:
            results.append(
                _replace(
                    refreshed,
                    status="invalid_metadata",
                    detail="missing source metadata",
                    current_revision=None,
                    available_revision=None,
                )
            )
            continue

        is_dirty = fingerprint(refreshed, source) != source.content_fingerprint
        if is_dirty and not force:
            results.append(_replace(refreshed, status="skipped_dirty", detail=SKIPPED_DIRTY_DETAIL))
            continue

        try:
            overrides = install(refreshed, source)
        except Exception as exc:
            status = next(
                (status for error_type, status in error_statuses if isinstance(exc, error_type)),
                "source_unreachable",
            )
            results.append(_replace(refreshed, status=status, detail=str(exc)))
            continue

        results.append(
            _replace(
                refreshed,
                status="updated",
                detail=format_applied_update_detail(is_dirty=is_dirty, force=force),
                current_revision=source.installed_revision,
                **overrides,
            )
        )
    return results


def _replace(update: UpdateT, **changes: Any) -> UpdateT:
    return replace(cast("Any", update), **changes)
