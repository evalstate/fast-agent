from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fast_agent.commands.context import NonInteractiveCommandIOBase

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from fast_agent.commands.context import ModelReferenceSelection
    from fast_agent.types import PromptMessageExtended


class StubCommandIO(NonInteractiveCommandIOBase):
    """Configurable no-op CommandIO for command handler unit tests."""

    def __init__(
        self,
        *,
        text_responses: Sequence[str | None] = (),
        selection_responses: Sequence[str | None] = (),
        model_selection_responses: Sequence[str | None] = (),
        model_selection_response: str | None = None,
        arg_values: Mapping[str, str | None] | None = None,
        return_none_on_default: bool = False,
    ) -> None:
        self._text_responses = list(text_responses)
        self._selection_responses = list(selection_responses)
        self._model_selection_responses = (
            list(model_selection_responses)
            if model_selection_responses
            else ([model_selection_response] if model_selection_response is not None else [])
        )
        self._arg_values = dict(arg_values or {})
        self._return_none_on_default = return_none_on_default
        self.prompt_text_calls: list[tuple[str, str | None, bool]] = []
        self.prompted_args: list[tuple[str, str | None, bool]] = []
        self.last_initial_provider: str | None = None
        self.last_default_model: str | None = None
        self.history_overviews: list[tuple[str, list[PromptMessageExtended], object | None]] = []
        self.emitted: list[Any] = []

    async def emit(self, message: Any) -> None:
        self.emitted.append(message)

    async def prompt_text(
        self,
        prompt: str,
        *,
        default: str | None = None,
        allow_empty: bool = True,
    ) -> str | None:
        self.prompt_text_calls.append((prompt, default, allow_empty))
        if self._text_responses:
            return self._text_responses.pop(0)
        return None if self._return_none_on_default else default

    async def prompt_selection(
        self,
        prompt: str,
        *,
        options: Sequence[str],
        allow_cancel: bool = False,
        default: str | None = None,
    ) -> str | None:
        del prompt, options, allow_cancel
        if self._selection_responses:
            return self._selection_responses.pop(0)
        return None if self._return_none_on_default else default

    async def prompt_model_selection(
        self,
        *,
        initial_provider: str | None = None,
        reference: ModelReferenceSelection | None = None,
        default_model: str | None = None,
    ) -> str | None:
        self.last_initial_provider = initial_provider
        self.last_default_model = default_model
        if self._model_selection_responses:
            return self._model_selection_responses.pop(0)
        return None

    async def prompt_argument(
        self,
        arg_name: str,
        *,
        description: str | None = None,
        required: bool = True,
    ) -> str | None:
        self.prompted_args.append((arg_name, description, required))
        return self._arg_values.get(arg_name)

    async def display_history_overview(
        self,
        agent_name: str,
        history: list[PromptMessageExtended],
        usage: Any = None,
    ) -> None:
        self.history_overviews.append((agent_name, list(history), usage))
