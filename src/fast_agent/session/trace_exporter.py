"""Session trace export service."""

from collections.abc import Callable, Collection
from pathlib import Path

from fast_agent.core.exceptions import AgentConfigError
from fast_agent.privacy.sanitizer import TraceSanitizer
from fast_agent.session.format import in_journal_store, is_journal
from fast_agent.session.session_manager import SessionManager
from fast_agent.session.trace_export_atif import AtifTraceWriter
from fast_agent.session.trace_export_codex import CodexTraceWriter
from fast_agent.session.trace_export_errors import (
    InvalidSessionExportTargetError,
    SessionExportAgentNotFoundError,
    SessionExportAmbiguousAgentError,
    SessionExportNoAgentsError,
    SessionExportNotFoundError,
    SessionExportPrivacyFilterError,
    SessionExportReadError,
    SessionExportWriteError,
    UnsupportedTraceExportFormatError,
)
from fast_agent.session.trace_export_hf import (
    DatasetTraceUploader,
    HuggingFaceDatasetTraceUploader,
    dataset_upload_url,
)
from fast_agent.session.trace_export_models import (
    ExportRequest,
    ExportResult,
    ResolvedSessionExport,
)
from fast_agent.utils.count_display import format_count
from fast_agent.utils.filename import sanitize_filename_component
from fast_agent.utils.text import strip_casefold, strip_str_to_none


def _select_agent_name(
    session_id: str, exportable: Collection[str], requested_agent: str | None
) -> str:
    if requested_agent is not None:
        if requested_agent not in exportable:
            raise SessionExportAgentNotFoundError(
                f"Agent '{requested_agent}' has no exportable history in session '{session_id}'."
            )
        return requested_agent

    if not exportable:
        raise SessionExportNoAgentsError(
            f"Session '{session_id}' has no exportable agent histories."
        )
    if len(exportable) > 1:
        available = ", ".join(sorted(exportable))
        raise SessionExportAmbiguousAgentError(
            f"Session '{session_id}' has multiple exportable agents: {available}. "
            "Please specify --agent."
        )
    return next(iter(exportable))


def _export_summary_message(
    resolved: ResolvedSessionExport,
    *,
    export_format: str,
) -> str:
    user_messages = 0
    assistant_messages = 0
    tool_calls = 0
    tool_results = 0
    for message in resolved.history:
        if message.role == "user":
            user_messages += 1
        elif message.role == "assistant":
            assistant_messages += 1
        if message.tool_calls is not None:
            tool_calls += len(message.tool_calls)
        if message.tool_results is not None:
            tool_results += len(message.tool_results)

    return (
        f"Export: preparing {export_format} trace for agent '{resolved.agent_name}' "
        f"from {format_count(len(resolved.history), 'message')}: "
        f"{user_messages:,} user, {assistant_messages:,} assistant, "
        f"{format_count(tool_calls, 'tool call')}, {format_count(tool_results, 'tool result')}."
    )


class SessionTraceExporter:
    """Resolve persisted sessions and export them in trace formats."""

    def __init__(
        self,
        *,
        session_manager: SessionManager,
        dataset_uploader: DatasetTraceUploader | None = None,
        privacy_sanitizer: TraceSanitizer | None = None,
        progress_callback: Callable[[str], None] | None = None,
    ) -> None:
        self._session_manager = session_manager
        self._dataset_uploader = dataset_uploader
        self._privacy_sanitizer = privacy_sanitizer
        self._progress_callback = progress_callback

    def export(self, request: ExportRequest) -> ExportResult:
        session_dir = self._resolve_session_dir(
            target=request.target,
            current_session_id=request.current_session_id,
        )
        resolved = self._resolve_journal(session_dir, request.agent_name)
        output_path = self._resolve_output_path(request, resolved)
        if in_journal_store(output_path):
            raise SessionExportWriteError("Export destination must be outside the journal store.")
        self._emit_progress(_export_summary_message(resolved, export_format=request.format))
        writer = self._writer_for_format(request.format, privacy_filter=request.privacy_filter)
        try:
            result = writer.write(resolved, output_path)
        except OSError as exc:
            raise SessionExportWriteError(
                f"Failed to write trace export to {output_path}: {exc}"
            ) from exc
        hf_url = request.hf_url
        if hf_url is None and request.hf_dataset is not None:
            hf_url = dataset_upload_url(
                dataset_repo=request.hf_dataset,
                trace_path=result.output_path,
                dataset_path=request.hf_dataset_path,
            )
        if hf_url is None:
            return result
        uploader = self._dataset_uploader or HuggingFaceDatasetTraceUploader()
        upload = uploader.upload(
            trace_path=result.output_path,
            hf_url=hf_url,
        )
        return ExportResult(
            session_id=result.session_id,
            agent_name=result.agent_name,
            format=result.format,
            output_path=result.output_path,
            record_count=result.record_count,
            upload=upload,
            redaction=result.redaction,
        )

    def _emit_progress(self, message: str) -> None:
        if self._progress_callback is not None:
            self._progress_callback(message)

    def _resolve_journal(
        self, session_dir: Path, requested_agent: str | None
    ) -> ResolvedSessionExport:
        from fast_agent.session.journal import application, retention
        from fast_agent.session.journal.catalog import Pinned
        from fast_agent.session.journal.export import resolve_saved

        try:
            with retention.reading(session_dir):
                snapshot = application.read_snapshot(
                    session_dir, workspace=self._session_manager.workspace_dir
                )
                # The projection, not metadata for configured siblings, owns history.
                name = _select_agent_name(
                    snapshot.manifest.session_id, snapshot.view.agents, requested_agent
                )
                return resolve_saved(Pinned(snapshot, name))
        except (AgentConfigError, OSError, ValueError) as exc:
            raise SessionExportReadError(
                f"Failed to load session journal from {session_dir}: {exc}"
            ) from exc

    def _resolve_session_dir(
        self,
        *,
        target: str | Path | None,
        current_session_id: str | None,
    ) -> Path:
        if isinstance(target, Path):
            return self._resolve_session_path_target(target)

        target_text = strip_str_to_none(target)
        if target_text:
            if strip_casefold(target_text) == "latest":
                return self._resolve_latest_session_dir()
            candidate_path = Path(target_text).expanduser()
            if candidate_path.exists():
                return self._resolve_session_path_target(candidate_path)
            return self._resolve_named_session_dir(target_text)

        if current_session_id:
            return self._resolve_named_session_dir(current_session_id)
        return self._resolve_latest_session_dir()

    def _resolve_latest_session_dir(self) -> Path:
        sessions = self._session_manager.list_sessions()
        if not sessions:
            raise SessionExportNotFoundError("No sessions found.")
        return self._resolve_named_session_dir(sessions[0].session_id)

    def _resolve_named_session_dir(self, target: str) -> Path:
        session_name = self._session_manager.resolve_session_name(target)
        if session_name is None:
            raise SessionExportNotFoundError(f"Session not found: {target}")
        session_dir = self._session_manager.base_dir / session_name
        metadata_path = session_dir / "session.json"
        if not session_dir.is_dir() or not metadata_path.exists():
            raise SessionExportNotFoundError(f"Session not found: {target}")
        return session_dir

    def _resolve_session_path_target(self, target_path: Path) -> Path:
        # Let the journal reader open each component without following links.
        path = target_path.expanduser().absolute()
        if is_journal(path):
            return path
        if path.name == "session.json" and is_journal(path.parent):
            return path.parent
        if not path.exists():
            raise SessionExportNotFoundError(f"Session not found: {target_path}")
        raise InvalidSessionExportTargetError(
            "Expected a journal session directory or its session.json manifest. "
            "Migrate legacy sessions before exporting."
        )

    def _resolve_output_path(
        self,
        request: ExportRequest,
        resolved: ResolvedSessionExport,
    ) -> Path:
        workspace_dir = self._session_manager.workspace_dir.resolve()
        output_path = request.output_path
        if output_path is None:
            format_suffix = request.format
            if request.privacy_filter:
                format_suffix = f"{format_suffix}-privacy"
            agent_filename = sanitize_filename_component(resolved.agent_name, fallback="agent")
            extension = "json" if request.format == "atif" else "jsonl"
            filename = f"{resolved.session_id}__{agent_filename}__{format_suffix}.{extension}"
            return (workspace_dir / filename).resolve()
        output_path = output_path.expanduser()
        if not output_path.is_absolute():
            output_path = (workspace_dir / output_path).resolve()
        else:
            output_path = output_path.resolve()
        return output_path

    def _resolve_sanitizer(self, *, privacy_filter: bool) -> TraceSanitizer | None:
        if not privacy_filter:
            return None
        if self._privacy_sanitizer is None:
            raise SessionExportPrivacyFilterError(
                "Privacy filtering was requested, but no privacy filter backend is configured."
            )
        return self._privacy_sanitizer

    def _writer_for_format(
        self,
        export_format: str,
        *,
        privacy_filter: bool,
    ) -> CodexTraceWriter | AtifTraceWriter:
        if export_format == "codex":
            return CodexTraceWriter(
                sanitizer=self._resolve_sanitizer(privacy_filter=privacy_filter),
                progress_callback=self._progress_callback,
            )
        if export_format == "atif":
            return AtifTraceWriter(
                sanitizer=self._resolve_sanitizer(privacy_filter=privacy_filter),
            )
        raise UnsupportedTraceExportFormatError(
            f"Unsupported session export format: {export_format}"
        )
