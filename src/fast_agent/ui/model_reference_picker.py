"""Live sheet for mapping model reference tokens to models."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

from rich.cells import cell_len
from rich.text import Text

from fast_agent.ui.live.sheet_host import (
    InputEvent,
    KeyEvent,
    ListItem,
    ListSheet,
    SheetStep,
)
from fast_agent.ui.live.styles import resolve_style, sanitize_display_text
from fast_agent.ui.sheet_hints import PRIO_ACTION, action_hint, list_hints

if TYPE_CHECKING:
    from fast_agent.llm.model_reference_config import ModelReferenceWriteTarget
    from fast_agent.ui.sheet_primitives import SheetFrame

type ModelReferencePickerPriority = Literal["required", "repair", "recommended", "configured"]
type ModelReferencePickerAction = Literal["set", "unset", "custom", "done"]


@dataclass(frozen=True)
class ModelReferencePickerItem:
    token: str
    priority: ModelReferencePickerPriority
    status: str
    summary: str
    current_value: str | None
    references: tuple[str, ...]
    removable: bool = False


@dataclass(frozen=True)
class ModelReferencePickerResult:
    action: ModelReferencePickerAction
    token: str | None


def _reference_choice(item: ModelReferencePickerItem) -> ListItem[ModelReferencePickerResult]:
    configured = item.priority == "configured"
    muted = resolve_style("muted")
    value = sanitize_display_text(item.current_value or "", preserve_newlines=False)
    used_by = sanitize_display_text(", ".join(item.references), preserve_newlines=False)
    preview = [Text(sanitize_display_text(item.summary, preserve_newlines=False))]
    if item.current_value is not None:
        preview.append(Text.assemble(("Current  ", muted), value or "<empty>"))
    if used_by:
        preview.append(Text.assemble(("Used by  ", muted), used_by))
    return ListItem(
        key=item.token,
        label=sanitize_display_text(item.token, preserve_newlines=False),
        value=ModelReferencePickerResult("set", item.token),
        meta=value
        if configured and value
        else sanitize_display_text(item.status, preserve_newlines=False),
        meta_slot="state.attention" if item.priority in ("required", "repair") else "muted",
        trail="" if configured else item.priority,
        search_blob=f"{value} {used_by}",
        preview=tuple(preview),
    )


class ModelReferencePickerSheet(ListSheet[ModelReferencePickerResult]):
    def __init__(
        self,
        items: tuple[ModelReferencePickerItem, ...],
        *,
        dry_run: bool = False,
        target: ModelReferenceWriteTarget = "env",
    ) -> None:
        self._dry_run = dry_run
        self._destination = "Project config" if target == "project" else "fast-agent home"
        self._references = {item.token: item for item in items}
        self._removing: str | None = None
        configured = sum(item.priority == "configured" for item in items)
        self._summary = f"{len(items) - configured} to set · {configured} configured"
        super().__init__(
            "Model references · dry run" if dry_run else "Model references",
            [
                *map(_reference_choice, items),
                ListItem(
                    "custom",
                    "Add a new reference…",
                    ModelReferencePickerResult("custom", None),
                    preview=(Text("Enter a name such as $team.reviewer, then choose a model."),),
                ),
                ListItem(
                    "done",
                    "Done",
                    ModelReferencePickerResult("done", None),
                    preview=(Text("Return to the shell. Your saved references stay in place."),),
                ),
            ],
        )

    @property
    def _item(self) -> ModelReferencePickerItem | None:
        if not self._filtered:
            return None
        return self._references.get(self._filtered[self._nav.cursor].key)

    def frame(self, *, cols: int = 80) -> SheetFrame:
        frame = super().frame()
        if not frame.rows:
            return replace(
                frame,
                empty_message="No matches. Esc clears the filter.",
                hints=list_hints(move=False, has_query=True),
            )
        row = frame.rows[frame.cursor]
        if self._removing is not None:
            verb = "preview" if self._dry_run else "remove"
            return replace(
                frame,
                prompt=f"Remove {row.label}?",
                summary="",
                query=None,
                preview=(
                    Text.assemble(("Target  ", resolve_style("muted")), self._destination),
                    Text("Saved models and chats stay available."),
                ),
                hints=list_hints(move=False, enter=verb, esc="back"),
            )
        item = self._item
        actions = ()
        if item is not None:
            verb = "edit" if item.priority == "configured" else "set"
            if item.removable:
                actions = (action_hint("delete", "remove", priority=PRIO_ACTION),)
        else:
            verb = "add" if row.key == "custom" else "done"
        return replace(
            frame,
            summary=frame.summary if frame.query else self._summary,
            query_placeholder="name, model or agent…" if cols >= 36 else "name or model…",
            fit_rows=True,
            preview_share=0.45,
            echo=row.label if cell_len(row.label) + len(row.trail) + 5 > cols else None,
            echo_label="",
            hints=list_hints(
                enter=verb, actions=actions, has_query=bool(frame.query), esc="cancel"
            ),
        )

    def handle(self, event: InputEvent) -> SheetStep[ModelReferencePickerResult]:
        key = event.name if isinstance(event, KeyEvent) else None
        if self._removing is not None:
            if key == "enter":
                return SheetStep(
                    done=True, result=ModelReferencePickerResult("unset", self._removing)
                )
            self._removing = None
            if key == "escape":
                return SheetStep()
        if key == "delete":
            item = self._item
            if item and item.removable:
                self._removing = item.token
            return SheetStep()
        return super().handle(event)


async def run_model_reference_picker_async(
    items: tuple[ModelReferencePickerItem, ...],
    *,
    dry_run: bool = False,
    target: ModelReferenceWriteTarget = "env",
) -> ModelReferencePickerResult | None:
    """Run the interactive reference picker."""
    from fast_agent.ui.live.standalone import run_standalone_sheet

    return await run_standalone_sheet(
        ModelReferencePickerSheet(items, dry_run=dry_run, target=target)
    )
