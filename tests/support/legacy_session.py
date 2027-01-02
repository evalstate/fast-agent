"""Inert historical input for upgrade tests. Not a second session manager."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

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
) -> Path:
    directory = home / "sessions" / session_id
    directory.mkdir(parents=True)
    history = f"history_{agent}.json"
    snapshot = {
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
    (directory / "session.json").write_text(json.dumps(snapshot), encoding="utf-8")
    (directory / history).write_bytes(to_json_bytes([Prompt.user(text), Prompt.assistant(text)]))
    return directory
