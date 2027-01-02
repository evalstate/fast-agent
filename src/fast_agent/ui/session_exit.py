"""Exit and resume messages for interactive sessions."""

from __future__ import annotations

from shlex import quote
from typing import TYPE_CHECKING

from rich.text import Text

if TYPE_CHECKING:
    from fast_agent.session.session_manager import SessionManager


def format_session_exit_message(
    *,
    session_manager: "SessionManager | None" = None,
    lead: str = "",
) -> Text:
    prefix = f"{lead}exiting fast-agent session." if lead else "Exiting fast-agent session."
    if session_manager is None:
        return Text(prefix, style="red")
    session = session_manager.current_session
    if session is None or not session.has_persisted_content():
        return Text(prefix, style="red")

    from fast_agent.session import display_session_name

    session_id = session.session_id
    label = display_session_name(session_id, session_format=session.snapshot.schema_version)
    if label != session_id and session_manager.resolve_session_name(label) != session_id:
        label = session_id
    message = Text(f"{prefix}\nResume with:\n", style="red")
    message.append(f"fast-agent --resume {quote(label)}", style="bold red")
    return message
