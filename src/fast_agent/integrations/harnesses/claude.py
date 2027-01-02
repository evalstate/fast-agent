"""Claude Code: bind a live PID pointer and deduplicate assistant blocks by request."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from fast_agent.llm.provider_types import Provider
from fast_agent.llm.usage_tracking import (
    CompletionTokenUsage,
    PromptTokenUsage,
    TurnUsage,
    UsageSchema,
)

from ._jsonl import JsonlUsage, token_count


def discover(pid: int, created_ms: int) -> ClaudeUsage | None:
    root = Path(os.getenv("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    metadata = root / "sessions" / f"{pid}.json"
    if not metadata.is_file() or metadata.stat().st_size > 64 * 1024:
        return None
    pointer = json.loads(metadata.read_bytes())
    if (
        pointer["pid"] != pid
        or type(pointer["startedAt"]) is not int
        or pointer["startedAt"] < created_ms
    ):
        return None
    # A stale PID file can survive a crash. Claude records Linux start ticks;
    # elsewhere rely on its PID and launch timestamp, not a Linux-specific ID.
    if sys.platform == "linux" and pointer.get("procStart"):
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        if stat.rsplit(")", 1)[1].split()[19] != str(pointer["procStart"]):
            return None
    sid = str(UUID(pointer["sessionId"]))
    projects = root / "projects"
    slug = re.sub(r"[^a-zA-Z0-9]", "-", pointer["cwd"])
    path = projects / slug / f"{sid}.jsonl"
    # The pointer is short-lived in print mode. Remember this ID even if
    # the first transcript write hasn't happened yet.
    return ClaudeUsage(path, sid, created_ms, identified=True)


@dataclass(slots=True)
class ClaudeUsage(JsonlUsage):
    _requests: set[str] = field(default_factory=set)

    def _transcript_path(self) -> Path | None:
        projects = self.path.parent.parent
        if not self.path.is_file() and not self.offset:
            # Claude can shorten long slugs or use a worktree's main
            # project. Only look for this exact UUID, never by recency.
            matches = list(projects.glob(f"*/{self.session_id}.jsonl"))
            if len(matches) != 1:
                return None
            self.path = matches[0]
        return self.path if self.path.resolve().is_relative_to(projects.resolve()) else None

    def _usage(self, row: dict[str, Any]) -> TurnUsage | None:
        if (
            row.get("type") != "assistant"
            or row.get("isSidechain")
            or row.get("sessionId") != self.session_id
        ):
            return None
        request = row.get("requestId")
        if not isinstance(request, str) or not request or request in self._requests:
            return None
        timestamp = self._new_timestamp(row)
        if timestamp is None:
            self._requests.add(request)
            return None
        message = row["message"]
        usage = message["usage"]
        fresh = token_count(usage["input_tokens"])
        read = token_count(usage.get("cache_read_input_tokens", 0))
        write = token_count(usage.get("cache_creation_input_tokens", 0))
        creation = usage.get("cache_creation") or {}
        call = TurnUsage(
            provider=Provider.ANTHROPIC,
            usage_schema=UsageSchema.ANTHROPIC,
            model=message["model"],
            cost_is_approx=True,
            timestamp=timestamp,
            prompt=PromptTokenUsage(
                total=fresh + read + write, uncached=fresh, cache_read=read, cache_write=write
            ),
            completion=CompletionTokenUsage(total=token_count(usage["output_tokens"])),
            service_tier=usage.get("service_tier"),
            raw_usage={
                "cache_creation": {
                    k: token_count(creation[k])
                    for k in ("ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
                    if type(creation.get(k)) is int
                },
                "speed": "fast" if usage.get("speed") == "fast" else "standard",
            },
        )
        # Thinking, text and tool blocks can repeat the same billed request.
        self._requests.add(request)
        return call
