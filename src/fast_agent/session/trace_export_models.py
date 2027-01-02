"""Shared models for session trace export."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from fast_agent.privacy.sanitizer import RedactionSummary
from fast_agent.session.snapshot import SessionSnapshot
from fast_agent.types import PromptMessageExtended

ExportFormat = Literal["codex", "atif"]


@dataclass(frozen=True, slots=True)
class ExportRequest:
    """Typed input for session trace export."""

    target: str | Path | None
    agent_name: str | None
    output_path: Path | None
    hf_url: str | None = None
    hf_dataset: str | None = None
    hf_dataset_path: str | None = None
    format: str = "codex"
    current_session_id: str | None = None
    privacy_filter: bool = False
    privacy_filter_path: Path | None = None
    download_privacy_filter: bool = False
    privacy_filter_variant: str | None = None


@dataclass(frozen=True, slots=True)
class DatasetUploadResult:
    """Remote Hugging Face upload details for an exported trace."""

    repo_id: str
    path_in_repo: str
    commit_url: str
    file_url: str
    destination_url: str | None = None
    destination_label: str = "dataset"


@dataclass(frozen=True, slots=True)
class ResolvedSessionExport:
    """Resolved session export payload ready for a format writer."""

    session_id: str
    # Path-free sources have no legacy archives or child directories to discover.
    session_dir: Path | None
    snapshot: SessionSnapshot
    agent_name: str
    history_path: Path | None
    history: list[PromptMessageExtended]
    message_timestamps: tuple[datetime | None, ...]


@dataclass(frozen=True, slots=True)
class ExportResult:
    """Result from a completed session trace export."""

    session_id: str
    agent_name: str
    format: ExportFormat
    output_path: Path
    record_count: int
    upload: DatasetUploadResult | None = None
    redaction: RedactionSummary | None = None
