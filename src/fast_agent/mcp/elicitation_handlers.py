"""
Predefined elicitation handlers for different use cases.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from mcp_types import (
    ElicitRequestFormParams,
    ElicitRequestParams,
    ElicitRequestURLParams,
    ElicitResult,
    ErrorData,
)
from pydantic import ValidationError

from fast_agent.core.logging.logger import get_logger
from fast_agent.utils.text import strip_casefold

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from mcp.client.session import ClientRequestContext, ElicitationFnT

    from fast_agent.human_input.types import HumanInputResponse

ElicitationContent = dict[str, str | int | float | bool | list[str] | None]


class URLElicitationQueue(Protocol):
    """Accept URL elicitation details for deferred request-result display."""

    def __call__(
        self,
        *,
        message: str,
        url: str,
        elicitation_id: str | None,
    ) -> bool: ...


logger = get_logger(__name__)

_display_url_elicitations_now: ContextVar[bool] = ContextVar(
    "fast_agent_display_url_elicitations_now", default=False
)


@contextmanager
def display_url_elicitations_now() -> Generator[None]:
    """Show URL elicitations immediately instead of deferring them to the request result.

    Used while a long-running request (e.g. an MCP task waiting to terminal) is still in
    flight, where the server may block on the user visiting the URL before it can finish.
    """
    token = _display_url_elicitations_now.set(True)
    try:
        yield
    finally:
        _display_url_elicitations_now.reset(token)


_BOOLEAN_RESPONSE_VALUES = {
    "yes": True,
    "y": True,
    "true": True,
    "1": True,
    "no": False,
    "n": False,
    "false": False,
    "0": False,
}


@dataclass(frozen=True, slots=True)
class _ElicitationContextInfo:
    agent_name: str
    server_name: str
    server_info: dict[str, str] | None
    queue_url_elicitation: URLElicitationQueue | None
    owner: object | None = None


def _required_schema_fields(requested_schema: dict[str, Any]) -> list[str]:
    required = requested_schema.get("required", [])
    if not isinstance(required, list):
        return []
    return [field for field in required if isinstance(field, str)]


def _validate_required_fields(
    content: ElicitationContent,
    requested_schema: dict[str, Any],
) -> bool:
    for field in _required_schema_fields(requested_schema):
        if field not in content:
            logger.warning(f"Missing required field '{field}' in elicitation response")
            return False
    return True


def _parse_boolean_response(response_data: str) -> bool | None:
    return _BOOLEAN_RESPONSE_VALUES.get(strip_casefold(response_data))


def _parse_integer_response(response_data: str) -> int | None:
    try:
        return int(response_data)
    except ValueError:
        return None


def _parse_number_response(response_data: str) -> float | None:
    try:
        return float(response_data)
    except ValueError:
        return None


_SCALAR_FIELD_PARSERS: dict[str, Callable[[str], str | int | float | bool | None]] = {
    "boolean": _parse_boolean_response,
    "integer": _parse_integer_response,
    "number": _parse_number_response,
}


def _parse_single_field_value(
    response_data: str,
    field_type: object,
) -> str | int | float | bool | None:
    parser = _SCALAR_FIELD_PARSERS.get(field_type) if isinstance(field_type, str) else None
    if parser is not None:
        return parser(response_data)
    return response_data


def _parse_single_field_response(
    response_data: str,
    requested_schema: dict[str, Any],
) -> ElicitationContent | None:
    properties = requested_schema.get("properties", {})
    if not isinstance(properties, dict) or len(properties) != 1:
        logger.warning("Text response provided for multi-field schema")
        return None

    field_name = next(iter(properties))
    if not isinstance(field_name, str):
        return None
    field_def = properties[field_name]
    field_type = field_def.get("type") if isinstance(field_def, dict) else None
    value = _parse_single_field_value(response_data, field_type)
    if value is None and field_type in _SCALAR_FIELD_PARSERS:
        return None

    return {field_name: value}


def _parse_elicitation_content(
    response: "HumanInputResponse",
    requested_schema: dict[str, Any] | None,
) -> ElicitationContent | None:
    response_data = response.response.strip()
    if requested_schema is None:
        return {"response": response_data}

    try:
        loaded = json.loads(response_data)
    except json.JSONDecodeError:
        content = _parse_single_field_response(response_data, requested_schema)
    else:
        if not isinstance(loaded, dict):
            logger.warning("JSON elicitation response must be an object")
            return None
        content = loaded

    if content is None or not _validate_required_fields(content, requested_schema):
        return None
    return content


async def auto_cancel_elicitation_handler(
    context: ClientRequestContext,
    params: ElicitRequestParams,
) -> ElicitResult | ErrorData:
    """Handler that automatically cancels all elicitation requests.

    Useful for production deployments where you want to advertise elicitation
    capability but automatically decline all requests.
    """
    del context
    if isinstance(params, ElicitRequestURLParams):
        logger.info("Auto-cancelling URL elicitation request")
    else:
        logger.info(f"Auto-cancelling elicitation request: {params.message}")
    return ElicitResult(action="cancel")


def _elicitation_context_info(
    *,
    agent_name: str,
    server_name: str,
    server_info: dict[str, str] | None = None,
    queue_url_elicitation: URLElicitationQueue | None = None,
    owner: object | None = None,
) -> _ElicitationContextInfo:
    return _ElicitationContextInfo(
        agent_name=agent_name,
        server_name=server_name,
        server_info=server_info,
        queue_url_elicitation=queue_url_elicitation,
        owner=owner,
    )


async def _handle_url_elicitation(
    params: ElicitRequestURLParams,
    context_info: _ElicitationContextInfo,
) -> ElicitResult:
    from fast_agent.human_input.elicitation_handler import (
        elicitation_input_callback,
        has_live_elicitation_prompt,
    )
    from fast_agent.human_input.elicitation_state import elicitation_state

    if elicitation_state.is_disabled(context_info.server_name):
        logger.info(
            f"Auto-cancelling URL elicitation for disabled server: {context_info.server_name}"
        )
        return ElicitResult(action="cancel")

    url = str(params.url)
    elicitation_id = str(params.elicitation_id) if params.elicitation_id is not None else None
    logger.info(f"URL elicitation from {context_info.server_name}")

    if has_live_elicitation_prompt(context_info.owner):
        from fast_agent.human_input.types import HumanInputRequest

        request = HumanInputRequest(
            prompt=params.message,
            description=url,
            request_id=elicitation_id or f"elicit_url_{id(params)}",
            metadata={
                "agent_name": context_info.agent_name,
                "server_name": context_info.server_name,
                "elicitation": True,
                "mode": "url",
                "url": url,
                "requested_schema": {"mode": "url", "url": url},
            },
        )
        response = await elicitation_input_callback(
            request=request,
            agent_name=context_info.agent_name,
            server_name=context_info.server_name,
            server_info=context_info.server_info,
            owner=context_info.owner,
        )
        response_data = response.response.strip()
        if special_result := _special_elicitation_action(response_data, context_info.server_name):
            return special_result
        return ElicitResult(action="accept")

    queued = False
    if context_info.queue_url_elicitation is not None and not _display_url_elicitations_now.get():
        queued = context_info.queue_url_elicitation(
            message=params.message,
            url=url,
            elicitation_id=elicitation_id,
        )

    if not queued:
        from fast_agent.ui.console_display import ConsoleDisplay

        display = ConsoleDisplay()
        display.show_url_elicitation(
            message=params.message,
            url=url,
            server_name=context_info.server_name or "Unknown Server",
            agent_name=context_info.agent_name,
            elicitation_id=elicitation_id,
        )

    return ElicitResult(action="accept")


def _form_human_input_request(
    params: ElicitRequestFormParams,
    context_info: _ElicitationContextInfo,
):
    from fast_agent.human_input.types import HumanInputRequest

    requested_schema = params.requested_schema
    return HumanInputRequest(
        prompt=params.message,
        description=f"Schema: {requested_schema}" if requested_schema else None,
        request_id=f"elicit_{id(params)}",
        metadata={
            "agent_name": context_info.agent_name,
            "server_name": context_info.server_name,
            "elicitation": True,
            "requested_schema": requested_schema,
        },
    )


def _disable_server_elicitation(server_name: str) -> None:
    logger.warning(
        f"User requested to disable elicitation for server: {server_name} — disabling for session"
    )
    try:
        from fast_agent.human_input.elicitation_state import elicitation_state

        elicitation_state.disable_server(server_name)
    except Exception:
        # Do not fail the flow if state update fails.
        pass


def _special_elicitation_action(response_data: str, server_name: str) -> ElicitResult | None:
    if response_data == "__DECLINED__":
        return ElicitResult(action="decline")
    if response_data == "__CANCELLED__":
        return ElicitResult(action="cancel")
    if response_data == "__DISABLE_SERVER__":
        _disable_server_elicitation(server_name)
        return ElicitResult(action="cancel")
    return None


async def _handle_form_elicitation(
    params: ElicitRequestFormParams,
    context_info: _ElicitationContextInfo,
) -> ElicitResult:
    from fast_agent.human_input.elicitation_handler import elicitation_input_callback

    response = await elicitation_input_callback(
        request=_form_human_input_request(params, context_info),
        agent_name=context_info.agent_name,
        server_name=context_info.server_name,
        server_info=context_info.server_info,
        owner=context_info.owner,
    )

    response_data = response.response.strip()
    if special_result := _special_elicitation_action(response_data, context_info.server_name):
        return special_result

    content = _parse_elicitation_content(response, params.requested_schema)
    if content is None:
        return ElicitResult(action="decline")
    try:
        return ElicitResult(action="accept", content=content)
    except ValidationError:
        # SDK wire limits can be stricter than the form schema. Never truncate
        # selections or log the validation error, which includes submitted data.
        logger.warning("Declining elicitation response that failed MCP result validation")
        return ElicitResult(action="decline")


def make_forms_elicitation_handler(
    *,
    agent_name: str,
    server_name: str,
    server_info: dict[str, str] | None = None,
    queue_url_elicitation: URLElicitationQueue | None = None,
    owner: object | None = None,
) -> "ElicitationFnT":
    """Build a forms handler without relying on SDK session-attached state."""
    context_info = _elicitation_context_info(
        agent_name=agent_name,
        server_name=server_name,
        server_info=server_info,
        queue_url_elicitation=queue_url_elicitation,
        owner=owner,
    )

    async def handler(
        context: ClientRequestContext,
        params: ElicitRequestParams,
    ) -> ElicitResult | ErrorData:
        del context
        if isinstance(params, ElicitRequestURLParams):
            try:
                return await _handle_url_elicitation(params, context_info)
            except (KeyboardInterrupt, EOFError, TimeoutError):
                return ElicitResult(action="cancel")

        logger.info(f"Eliciting response for params: {params}")
        try:
            return await _handle_form_elicitation(params, context_info)
        except (KeyboardInterrupt, EOFError, TimeoutError):
            return ElicitResult(action="cancel")

    return handler


async def forms_elicitation_handler(
    context: ClientRequestContext, params: ElicitRequestParams
) -> ElicitResult | ErrorData:
    """
    Combined elicitation handler supporting both form and URL modes.

    For form mode: Uses interactive forms-based UI for data collection.
    For URL mode: Displays the URL inline for out-of-band user interaction.
    """
    return await make_forms_elicitation_handler(
        agent_name="Unknown Agent",
        server_name="Unknown Server",
    )(context, params)
