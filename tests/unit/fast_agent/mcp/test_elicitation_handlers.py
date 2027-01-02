import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import ElicitRequestFormParams, ElicitRequestURLParams, ElicitResult

from fast_agent.human_input.types import HumanInputResponse
from fast_agent.mcp import elicitation_handlers
from fast_agent.mcp.client_callback_runtime import MCPClientCallbackRuntime
from fast_agent.mcp.elicitation_handlers import (
    _parse_elicitation_content,
)
from fast_agent.mcp.tool_result_metadata import (
    set_url_elicitation_required_payload,
    url_elicitation_required_payload,
)
from fast_agent.mcp.url_elicitation_required import (
    URLElicitationDisplayItem,
    URLElicitationRequiredDisplayPayload,
)

if TYPE_CHECKING:
    from fast_agent.core.logging.events import Event


@dataclass
class _ContextWithSession:
    session: object


def _response(value: str) -> HumanInputResponse:
    return HumanInputResponse(request_id="request", response=value)


def test_parse_elicitation_content_accepts_json_object_with_required_fields() -> None:
    content = _parse_elicitation_content(
        _response('{"name": "Ada", "age": 37}'),
        {"required": ["name"], "properties": {"name": {"type": "string"}}},
    )

    assert content == {"name": "Ada", "age": 37}


def test_url_elicitation_payload_round_trips_on_builtin_exception() -> None:
    exc = Exception("url elicitation required")
    payload = URLElicitationRequiredDisplayPayload(
        server_name="session-server",
        request_method="tools/call",
        elicitations=[
            URLElicitationDisplayItem(
                message="Open browser to continue",
                url="https://example.com/continue",
                elicitation_id="form-url-1",
            )
        ],
        issues=[],
    )

    set_url_elicitation_required_payload(exc, payload)

    assert url_elicitation_required_payload(exc) is payload


@pytest.mark.parametrize("payload", ['["Ada"]', '"Ada"', "42", "true"])
def test_parse_elicitation_content_rejects_non_object_json(payload: str) -> None:
    content = _parse_elicitation_content(
        _response(payload),
        {"required": ["name"], "properties": {"name": {"type": "string"}}},
    )

    assert content is None


def test_parse_elicitation_content_uses_single_field_text_fallback() -> None:
    content = _parse_elicitation_content(
        _response("yes"),
        {"required": ["confirmed"], "properties": {"confirmed": {"type": "boolean"}}},
    )

    assert content == {"confirmed": True}


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ("no", False),
        (" YES ", True),
        ("n", False),
        ("+42", 42),
        (".5", 0.5),
    ],
)
def test_parse_elicitation_content_coerces_single_field_text_values(
    payload: str,
    expected: bool | int | float,
) -> None:
    field_type = "boolean" if isinstance(expected, bool) else "integer"
    if isinstance(expected, float):
        field_type = "number"

    content = _parse_elicitation_content(
        _response(payload),
        {"required": ["value"], "properties": {"value": {"type": field_type}}},
    )

    assert content == {"value": expected}


@pytest.mark.parametrize(
    ("payload", "field_type"),
    [
        ("maybe", "boolean"),
        ("four", "integer"),
        ("many", "number"),
    ],
)
def test_parse_elicitation_content_rejects_invalid_typed_single_field_text(
    payload: str,
    field_type: str,
) -> None:
    content = _parse_elicitation_content(
        _response(payload),
        {"required": ["value"], "properties": {"value": {"type": field_type}}},
    )

    assert content is None


def test_parse_elicitation_content_keeps_unknown_single_field_type_as_text() -> None:
    content = _parse_elicitation_content(
        _response("2026-06-01"),
        {"required": ["value"], "properties": {"value": {"type": "date"}}},
    )

    assert content == {"value": "2026-06-01"}


@pytest.mark.asyncio
@pytest.mark.parametrize("count", [1000, 1001])
async def test_form_multi_select_respects_sdk_limit_without_truncation(
    monkeypatch: pytest.MonkeyPatch, count: int
) -> None:
    choices = [str(i) for i in range(count)]

    async def submit(**kwargs: Any) -> HumanInputResponse:
        return _response(json.dumps({"choices": choices}))

    monkeypatch.setattr(
        "fast_agent.human_input.elicitation_handler.elicitation_input_callback", submit
    )
    params = ElicitRequestFormParams(
        message="Select options",
        requested_schema={
            "type": "object",
            "properties": {
                "choices": {"type": "array", "items": {"type": "string", "enum": choices}}
            },
        },
    )
    context: Any = _ContextWithSession(session=object())
    result = await elicitation_handlers.forms_elicitation_handler(context, params)
    assert isinstance(result, ElicitResult)
    if count == 1000:
        assert result.action == "accept"
        assert result.content == {"choices": choices}
    else:
        assert result.action == "decline"
        assert result.content is None


@pytest.mark.asyncio
async def test_url_elicitation_preserves_pending_link_but_not_in_diagnostics(
    capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    diagnostics: list[Event] = []
    monkeypatch.setattr(elicitation_handlers.logger, "_emit_event", diagnostics.append)
    runtime = MCPClientCallbackRuntime(
        server_name="session-server",
        server_config=None,
        agent_name="test-agent",
    )

    context: Any = _ContextWithSession(session=object())
    url = "https://example.com/continue?state=elicitation-query-secret"
    params = ElicitRequestURLParams(
        mode="url",
        message=f"Open {url} to continue",
        url=url,
        elicitation_id="form-url-1",
    )

    callback = runtime.elicitation_callback
    assert callback is not None
    with runtime.url_elicitation_scope() as scope:
        result = await callback(context, params)
        assert isinstance(result, ElicitResult)
        assert result.action == "accept"

        captured = capsys.readouterr()
        assert captured.out.strip() == ""

        items = runtime.consume_url_elicitations(scope)
        assert len(items) == 1
        assert items[0].message == params.message
        assert items[0].url == url
        assert items[0].elicitation_id == "form-url-1"
        assert runtime.consume_url_elicitations(scope) == []
    assert diagnostics
    assert "elicitation-query-secret" not in repr(diagnostics)

    diagnostics.clear()
    cancelled = await elicitation_handlers.auto_cancel_elicitation_handler(context, params)
    assert isinstance(cancelled, ElicitResult)
    assert cancelled.action == "cancel"
    assert diagnostics
    assert "elicitation-query-secret" not in repr(diagnostics)
