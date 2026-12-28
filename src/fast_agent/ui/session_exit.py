"""Session exit message shared by the live and classic UIs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from rich.text import Text

if TYPE_CHECKING:
    from fast_agent.session.session_manager import SessionManager


def format_session_exit_message(
    *,
    session_manager: "SessionManager | None" = None,
    lead: str = "",
) -> Text:
    session = session_manager.current_session if session_manager is not None else None
    prefix = f"{lead}exiting fast-agent session." if lead else "Exiting fast-agent session."
    if session is None or not session.has_persisted_content():
        return Text(prefix, style="red")
    message = Text(f"{prefix}\nResume with:\n", style="red")
    message.append(f"fast-agent --resume {session.session_id}", style="bold red")
    return message
