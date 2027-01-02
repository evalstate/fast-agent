"""Inert historical input for upgrade tests. Not a second session manager."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Literal

from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_serialization import to_json_bytes

if TYPE_CHECKING:
    from pathlib import Path


def write_legacy_session(
    home: Path,
    workspace: Path,
    session_id: str,
    *,
    agent: str = "agent",
    text: str = "imported message",
    model_spec: str = "passthrough",
    parent: Path | None = None,
    tool: Literal["hc", "subagent"] = "hc",
) -> Path:
    directory = (parent / "children" if parent else home / "sessions") / session_id
    directory.mkdir(parents=True)
    history = f"history_{agent}.json"
    snapshot: dict[str, object] = {
        "schema_version": 8,
        "session_id": session_id,
        "created_at": "2026-01-01T00:00:00Z",
        "last_activity": "2026-01-01T00:01:00Z",
        "metadata": {"first_user_preview": text},
        "continuation": {
            "cwd": str(workspace.resolve()),
            "agents": {agent: {"history_file": history, "model_spec": model_spec}},
        },
    }
    if parent is not None:
        snapshot["metadata"] = {
            "extras": {
                "subagent_alias": "01_research",
                "subagent_ordinal": 1,
                "subagent_label": "Research",
                "subagent_task_preview": text,
                "untrusted_extra": "not migrated",
            }
        }
        snapshot["execution"] = {
            "resumable": False,
            "status": "completed",
            "started_at": snapshot["created_at"],
            "completed_at": snapshot["last_activity"],
            "child_link": {
                "parent_session_id": parent.name,
                "parent_agent_name": "agent",
                "tool_name": tool,
                "parent_tool_call_id": "call-1" if tool == "subagent" else None,
                "hc_name": "research-worker" if tool == "hc" else None,
                "hc_terminal_id": "t5" if tool == "hc" else None,
            },
            "terminal_attachment": {"terminal_id": "t5", "active": True},
        }
    (directory / "session.json").write_text(json.dumps(snapshot), encoding="utf-8")
    (directory / history).write_bytes(to_json_bytes([Prompt.user(text), Prompt.assistant(text)]))
    return directory
