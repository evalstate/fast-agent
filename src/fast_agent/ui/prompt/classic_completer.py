"""Adapt shared completion edits to the classic prompt_toolkit host."""

from __future__ import annotations

from typing import TYPE_CHECKING

from prompt_toolkit.application.current import get_app_or_none
from prompt_toolkit.completion import Completer, Completion

from fast_agent.ui.prompt.completer import CompletionEngine

if TYPE_CHECKING:
    from collections.abc import Iterator

    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document


class AgentCompleter(CompletionEngine, Completer):
    def _invalidate_prompt(self) -> None:
        app = get_app_or_none()
        if app is not None:
            app.invalidate()

    def get_completions(
        self, document: Document, complete_event: CompleteEvent | None
    ) -> Iterator[Completion]:
        for edit in self.complete(
            document.text_before_cursor,
            completion_requested=bool(complete_event and complete_event.completion_requested),
            text_inserted=bool(complete_event and complete_event.text_inserted),
        ):
            yield Completion(
                edit.text,
                start_position=edit.start_position,
                display=edit.display,
                display_meta=edit.display_meta,
            )
