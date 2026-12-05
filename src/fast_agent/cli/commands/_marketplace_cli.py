"""Shared Typer/Rich helpers for marketplace CLI subcommands."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fast_agent.cli.command_support import resolve_context_string_option
from fast_agent.cli.display import (
    DetailDisplayRow,
    UpdateDisplayRow,
    print_detail_section,
    print_section_header,
    print_update_table,
    print_warning,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import typer
    from rich.console import Console


def resolve_marketplace_registry(
    ctx: typer.Context,
    command_registry: str | None,
    *,
    default_url: Callable[[], str],
) -> str:
    ctx_registry = resolve_context_string_option(
        ctx,
        key="registry",
        command_value=command_registry,
    )
    return ctx_registry or default_url()


def print_marketplace_updates(
    console: Console,
    updates: Sequence[Any],
    *,
    dir_attr: str,
    format_revision_short: Callable[[str | None], str],
    title: str | None = None,
    detail_rows: Sequence[DetailDisplayRow] | None = None,
    empty_message: str | None = None,
) -> None:
    if title is not None:
        clean_title = title.rstrip(":")
        if detail_rows is not None:
            print_detail_section(console, clean_title, list(detail_rows))
        else:
            print_section_header(console, clean_title, color="blue")
    if empty_message is not None and not updates:
        print_warning(console, empty_message)
        return
    print_update_table(
        console,
        [
            UpdateDisplayRow(
                index=update.index,
                name=update.name,
                source_path=getattr(update, dir_attr),
                current_revision=update.current_revision,
                available_revision=update.available_revision,
                status=update.status,
                detail=update.detail,
            )
            for update in updates
        ],
        format_revision_short=format_revision_short,
    )
