"""Parent-scoped storage for temporary model-readable artifacts."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from fast_agent.core.exit_status import block_fast_exit
from fast_agent.core.logging.logger import get_logger
from fast_agent.tools.filesystem_tool_definitions import READ_TEXT_FILE_TOOL_NAME

if TYPE_CHECKING:
    from fast_agent.tools.execution_environment import (
        EnvironmentTemporaryArtifacts,
        TemporaryArtifact,
    )
    from fast_agent.tools.runtime_host import FileReadAccessProvider

TRANSIENT_ARTIFACT_MAX_BYTES = 2 * 1024 * 1024
TOOL_RESULT_ARTIFACT_MAX_BYTES = 32 * 1024 * 1024
TRANSIENT_ARTIFACT_QUOTA_MARKER = "\n[fast-agent temporary-file quota reached]\n"
# Back up to a line boundary only when one is this close to the cut; long lines are cut mid-line.
_LINE_BOUNDARY_WINDOW_BYTES = 64 * 1024
_ARTIFACT_NAME_PART = re.compile(r"^[A-Za-z0-9._-]+$")
logger = get_logger(__name__)


def validate_artifact_name_parts(*, prefix: str, suffix: str) -> None:
    """Reject path syntax in adapter-level filename fragments."""

    if not prefix or not suffix or not _ARTIFACT_NAME_PART.fullmatch(prefix + suffix):
        raise ValueError("Temporary artifact prefix and suffix must be filename-safe.")


def temporary_text_payload(content: str) -> bytes:
    """Encode artifact text with normalized line endings."""

    return content.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")


def bounded_temporary_text(content: str, *, max_bytes: int) -> tuple[bytes, bool]:
    """Encode a bounded UTF-8 prefix, ending on a nearby line boundary when one is available."""

    payload = temporary_text_payload(content)
    if len(payload) <= max_bytes:
        return payload, True

    marker = TRANSIENT_ARTIFACT_QUOTA_MARKER.encode("utf-8")
    retained_limit = max(0, max_bytes - len(marker))
    retained = payload[:retained_limit]
    last_newline = retained.rfind(b"\n", max(0, len(retained) - _LINE_BOUNDARY_WINDOW_BYTES))
    if last_newline >= 0:
        retained = retained[: last_newline + 1]
    while retained:
        try:
            retained.decode("utf-8")
            break
        except UnicodeDecodeError as exc:
            retained = retained[: exc.start]
    return retained + marker[: max_bytes - len(retained)], False


def format_retained_artifact_notice(
    *,
    path: str,
    retained_bytes: int,
    complete: bool,
    description: str,
    reader: str = READ_TEXT_FILE_TOOL_NAME,
) -> str:
    """Format the shared model-facing locator contract; ``reader`` names the file reader."""

    availability = (
        f"The complete {description} is available during this session at {path}."
        if complete
        else (
            f"The first {retained_bytes} bytes of the {description} are available during "
            f"this session at {path}; the temporary-file quota was reached."
        )
    )
    return (
        f"{availability} Use {reader} for selected line ranges or run a targeted "
        "search against that file; avoid reading the entire file unless necessary."
    )


@dataclass(frozen=True, slots=True)
class TransientArtifactResult:
    """Artifact details returned to a producer."""

    artifact: TemporaryArtifact
    notice: str


class TransientArtifactStore:
    """Track temporary files owned by one parent agent."""

    def __init__(
        self,
        environment: EnvironmentTemporaryArtifacts,
        *,
        host: FileReadAccessProvider | None = None,
    ) -> None:
        self._environment = environment
        self._host = host
        self._artifacts: list[TemporaryArtifact] = []
        self._lock = asyncio.Lock()
        self._closed = False

    async def write_text(
        self,
        *,
        producer: str,
        suffix: str,
        content: str,
        description: str,
        max_bytes: int = TRANSIENT_ARTIFACT_MAX_BYTES,
    ) -> TransientArtifactResult:
        async with self._lock:
            if self._closed:
                raise RuntimeError("Transient artifact store is closed.")
            artifact = await self._environment.write_temporary_text(
                prefix=f"fast-agent-{producer}-",
                suffix=suffix,
                content=content,
                max_bytes=max_bytes,
            )
            self._artifacts.append(artifact)
        return TransientArtifactResult(
            artifact=artifact,
            notice=format_retained_artifact_notice(
                path=artifact.path,
                retained_bytes=artifact.retained_bytes,
                complete=artifact.complete,
                description=description,
                reader=(
                    self._host.file_read_access.reader
                    if self._host is not None
                    else READ_TEXT_FILE_TOOL_NAME
                ),
            ),
        )

    async def write_complete_text(
        self,
        *,
        producer: str,
        suffix: str,
        content: str,
        description: str,
        max_bytes: int,
    ) -> TransientArtifactResult | None:
        """Write ``content`` only if it fits whole; formats such as JSON are useless when cut."""

        if len(temporary_text_payload(content)) > max_bytes:
            return None
        return await self.write_text(
            producer=producer,
            suffix=suffix,
            content=content,
            description=description,
            max_bytes=max_bytes,
        )

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            artifacts = list(reversed(self._artifacts))
            self._artifacts.clear()
        for artifact in artifacts:
            try:
                await self._environment.remove_temporary_artifact(artifact)
            except Exception:
                block_fast_exit("artifact.cleanup")
                logger.debug("Failed to remove temporary artifact")
                continue

    async def remove(self, artifact: TemporaryArtifact) -> None:
        """Remove one retained artifact without closing the parent store."""

        async with self._lock:
            if artifact not in self._artifacts:
                return
            await self._environment.remove_temporary_artifact(artifact)
            self._artifacts.remove(artifact)


__all__ = [
    "TRANSIENT_ARTIFACT_MAX_BYTES",
    "TRANSIENT_ARTIFACT_QUOTA_MARKER",
    "TOOL_RESULT_ARTIFACT_MAX_BYTES",
    "TransientArtifactResult",
    "TransientArtifactStore",
    "bounded_temporary_text",
    "format_retained_artifact_notice",
    "temporary_text_payload",
    "validate_artifact_name_parts",
]
