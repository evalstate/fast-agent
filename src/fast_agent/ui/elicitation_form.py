"""Public form API and standalone presentation of the shared Live form sheet."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from fast_agent.human_input.elicitation_validation import parse_elicitation_field_specs
from fast_agent.ui.live.model import ElicitationResponsePayload, ElicitationSheetRequest


def build_elicitation_request(
    *,
    schema: dict[str, Any] | None,
    message: str,
    agent_name: str,
    server_name: str,
    request_id: str | None = None,
) -> ElicitationSheetRequest:
    """Normalize a schema once, before any renderer owns the terminal."""
    raw = schema or {}
    is_url = raw.get("mode") == "url"
    return ElicitationSheetRequest(
        request_id=request_id or f"elicit-{uuid.uuid4().hex[:8]}",
        server_name=server_name,
        agent_name=agent_name,
        message=message or "Input requested",
        mode="url" if is_url else "form",
        url=str(raw.get("url") or "") or None,
        fields=[] if is_url else parse_elicitation_field_specs(schema, default_prompt=message),
        raw_schema=raw,
        can_disable_server=server_name not in ("", "__human_input__", "Unknown Server"),
    )


async def run_standalone_elicitation(
    request: ElicitationSheetRequest,
) -> ElicitationResponsePayload:
    from fast_agent.ui.live.clipboard import copy_text_pure
    from fast_agent.ui.live.sheet_host import ElicitationInteractiveSheet
    from fast_agent.ui.live.standalone import run_standalone_sheet

    sheet = ElicitationInteractiveSheet(request, copy_fn=copy_text_pure, standalone=True)
    return await run_standalone_sheet(sheet) or ElicitationResponsePayload(action="cancel")


@dataclass
class ElicitationForm:
    """Display a form in the owning Live session or inline on the terminal."""

    schema: dict[str, Any]
    message: str
    agent_name: str
    server_name: str

    async def run_async(self) -> tuple[str, dict[str, Any] | None]:
        from fast_agent.human_input.elicitation_handler import request_elicitation

        request = build_elicitation_request(
            schema=self.schema,
            message=self.message,
            agent_name=self.agent_name,
            server_name=self.server_name,
        )
        answer = await request_elicitation(request)
        if answer is None:
            return "cancel", None
        action = "disable" if answer.action == "disable_server" else answer.action
        return action, answer.data


async def show_simple_elicitation_form(
    schema: dict[str, Any], message: str, agent_name: str, server_name: str
) -> tuple[str, dict[str, Any] | None]:
    """Return a form action and typed data on acceptance."""
    return await ElicitationForm(schema, message, agent_name, server_name).run_async()


form_dialog = show_simple_elicitation_form
