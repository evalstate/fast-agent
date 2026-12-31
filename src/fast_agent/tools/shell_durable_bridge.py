"""State-owning collaborator for durable local background shell processes."""

import asyncio
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp_types import CallToolResult

from fast_agent.constants import (
    MAX_MANAGED_SHELL_PROCESSES,
    MAX_TERMINAL_OUTPUT_BYTE_LIMIT,
)
from fast_agent.tools.durable_processes import (
    DurableProcessError,
    DurableProcessOutput,
    DurableProcessRecordError,
    DurableProcessSnapshot,
    DurableProcessStore,
    DurableProcessStream,
)
from fast_agent.tools.local_shell_executor import LocalShellExecutor
from fast_agent.tools.output_paging import OutputPage, read_output_page
from fast_agent.tools.output_truncation import (
    format_output_truncation_notice,
    select_output_preview,
    split_output_byte_limit,
)
from fast_agent.tools.shell_output import (
    RUNNING_OUTPUT_GUIDANCE,
    process_output_preview,
)
from fast_agent.tools.shell_polling import (
    ProcessTerminationOutcome,
    compute_poll_wait_step,
    effective_read_output_limit,
    finalize_poll_result,
    prepend_text_content,
    process_not_found_result,
    text_result,
)
from fast_agent.tools.shell_process import (
    ManagedProcessSnapshot,
    ProcessResultMetadata,
    process_preview_result,
    process_result,
)
from fast_agent.tools.shell_program_value import PTC_STREAM_CHAR_LIMIT, StreamText
from fast_agent.tools.shell_tool_definitions import MinimalProcessReadOutputArguments
from fast_agent.utils.text import summarize_command

_BACKGROUND_FAILURE_TAIL_BYTES = 2000


@dataclass(slots=True)
class _DurableProcessCursor:
    """Per-process read cursors and poll lock owned by DurableProcessBridge."""

    poll_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    output_offset: int = 0
    total_output_offset: int = 0
    dropped_output_offset: int = 0
    observed_output_bytes: int = 0
    last_output_time: float | None = None
    sandbox_offsets: dict[DurableProcessStream, int] = field(default_factory=dict)
    sandbox_dropped_bytes: int = 0
    finished: bool = False


def durable_status(snapshot: DurableProcessSnapshot) -> str:
    state = snapshot.status.state
    if state in {"created", "starting", "running", "stopping"}:
        return "running"
    if state == "stopped":
        return "terminated"
    if state == "unavailable":
        return "unavailable"
    return "completed" if snapshot.status.exit_code == 0 else "failed"


def durable_elapsed_seconds(
    snapshot: DurableProcessSnapshot,
    *,
    status: str | None = None,
) -> float:
    resolved_status = status if status is not None else durable_status(snapshot)
    started_at = snapshot.status.started_at or snapshot.spec.created_at
    elapsed_at = time.time() if resolved_status == "running" else snapshot.status.updated_at
    return max(elapsed_at - started_at, 0.0)


def durable_managed_snapshot(snapshot: DurableProcessSnapshot) -> ManagedProcessSnapshot:
    status = durable_status(snapshot)
    return ManagedProcessSnapshot(
        process_id=snapshot.spec.process_id,
        command=snapshot.spec.command,
        working_directory=str(snapshot.spec.cwd),
        status=status,
        elapsed_seconds=durable_elapsed_seconds(snapshot, status=status),
        os_process_id=snapshot.status.child_pid,
        total_output_bytes=snapshot.output_total_bytes,
        exit_code=snapshot.status.exit_code,
        lifecycle="persistent",
        output_spool_path=None,
    )


def _durable_output_metadata(snapshot: DurableProcessSnapshot) -> ProcessResultMetadata:
    return {
        "total_output_bytes": snapshot.output_total_bytes,
        "stdout_bytes": snapshot.stdout_total_bytes,
        "stderr_bytes": snapshot.stderr_total_bytes,
        "retained_output_bytes": snapshot.output_bytes,
        "dropped_output_bytes": snapshot.output_dropped_bytes,
        "output_truncated": snapshot.output_dropped_bytes > 0,
    }


async def _read_spool_head_tail(
    store: DurableProcessStore,
    process_id: str,
    stream: DurableProcessStream,
    *,
    offset: int,
    end: int,
    head_bytes: int,
    tail_bytes: int,
) -> tuple[DurableProcessOutput, DurableProcessOutput]:
    return await asyncio.gather(
        asyncio.to_thread(
            store.read_output,
            process_id,
            stream=stream,
            offset=offset,
            limit=head_bytes,
        ),
        asyncio.to_thread(
            store.read_output,
            process_id,
            stream=stream,
            offset=end - tail_bytes,
            limit=tail_bytes,
        ),
    )


class DurableProcessBridge:
    """Owns durable process store access, per-process read cursors, launch, and polling."""

    def __init__(
        self,
        *,
        durable_process_root: Path | None,
        local_executor_enabled: bool,
        logger: Any,
        output_retention_byte_limit: int,
        session_id_provider: Callable[[], str | None] | None = None,
    ) -> None:
        self._logger = logger
        self._output_retention_byte_limit = output_retention_byte_limit
        self.session_id_provider = session_id_provider
        self._store: DurableProcessStore | None = None
        if durable_process_root is not None and local_executor_enabled:
            try:
                self._store = DurableProcessStore(durable_process_root)
            except (DurableProcessError, OSError) as exc:
                self._logger.warning(
                    f"Durable process storage is unavailable at {durable_process_root}: {exc}"
                )
        self._cursors: dict[str, _DurableProcessCursor] = {}

    @property
    def store(self) -> DurableProcessStore | None:
        return self._store

    @property
    def available(self) -> bool:
        return self._store is not None

    @property
    def root(self) -> Path | None:
        return self._store.root if self._store is not None else None

    def is_attached(self, process_id: str) -> bool:
        return process_id in self._cursors

    def attached_process_ids(self, *, active_only: bool = False) -> tuple[str, ...]:
        return tuple(
            pid for pid, cursor in self._cursors.items() if not active_only or not cursor.finished
        )

    def poll_lock(self, process_id: str) -> asyncio.Lock | None:
        cursor = self._cursors.get(process_id)
        return cursor.poll_lock if cursor is not None else None

    def active_attached_count(self) -> int:
        store = self._store
        if store is None:
            return 0
        active = 0
        for process_id in self._cursors:
            try:
                snapshot = store.get(process_id)
            except (DurableProcessRecordError, OSError):
                continue
            if durable_status(snapshot) == "running":
                active += 1
        return active

    def active_stored_count(self) -> int:
        store = self._store
        if store is None:
            return 0
        try:
            snapshots = store.discover()
        except OSError:
            return 0
        return sum(durable_status(snapshot) == "running" for snapshot in snapshots)

    def tool_metadata(self, process_id: str) -> dict[str, Any] | None:
        store = self._store
        if store is None or process_id not in self._cursors:
            return None
        try:
            snapshot = store.get(process_id)
        except DurableProcessRecordError:
            return None
        managed_snapshot = durable_managed_snapshot(snapshot)
        return {
            "command": snapshot.spec.command,
            "command_summary": summarize_command(snapshot.spec.command),
            "elapsed_seconds": managed_snapshot.elapsed_seconds,
            "os_process_id": snapshot.status.child_pid,
            "process_status": managed_snapshot.status,
            "has_observed_output": bool(snapshot.stdout_total_bytes or snapshot.stderr_total_bytes),
            **_durable_output_metadata(snapshot),
        }

    async def discover(self, *, active_only: bool = False) -> tuple[DurableProcessSnapshot, ...]:
        store = self._store
        if store is None:
            return ()
        try:
            return tuple(await asyncio.to_thread(store.discover, active_only=active_only))
        except (DurableProcessRecordError, OSError) as exc:
            self._logger.warning(f"Could not discover durable processes: {exc}")
            return ()

    async def attach(
        self,
        process_id: str,
        *,
        lock: asyncio.Lock,
        session_id: str | None = None,
    ) -> DurableProcessSnapshot:
        store = self._store
        if store is None:
            raise DurableProcessRecordError("Durable local processes are not available.")
        snapshot = await asyncio.to_thread(store.get, process_id)
        if session_id is not None:
            snapshot = await asyncio.to_thread(
                store.link_session,
                process_id,
                session_id=session_id,
            )
        async with lock:
            cursor = self._cursors.setdefault(process_id, _DurableProcessCursor())
            if snapshot.output_total_bytes > cursor.observed_output_bytes:
                cursor.last_output_time = time.monotonic()
            cursor.observed_output_bytes = snapshot.output_total_bytes
        return snapshot

    async def _load_snapshots(
        self,
        process_ids: Sequence[str],
    ) -> list[DurableProcessSnapshot]:
        store = self._store
        if store is None:
            return []
        snapshots: list[DurableProcessSnapshot] = []
        for process_id in sorted(process_ids):
            try:
                snapshots.append(await asyncio.to_thread(store.get, process_id))
            except DurableProcessRecordError:
                continue
        return snapshots

    async def snapshots_for_ids(
        self,
        process_ids: Sequence[str],
    ) -> list[ManagedProcessSnapshot]:
        snapshots = [
            durable_managed_snapshot(snapshot)
            for snapshot in await self._load_snapshots(process_ids)
        ]
        # Stop periodic reads of terminal records, but retain them for explicit polls.
        for snapshot in snapshots:
            if snapshot.status in ("completed", "terminated", "failed"):
                if cursor := self._cursors.get(snapshot.process_id):
                    cursor.finished = True
        return snapshots

    async def running_attached_snapshots(self) -> list[DurableProcessSnapshot]:
        return [
            snapshot
            for snapshot in await self._load_snapshots(tuple(self._cursors))
            if durable_status(snapshot) == "running"
        ]

    def register(self, snapshot: DurableProcessSnapshot) -> None:
        process_id = snapshot.spec.process_id
        self._cursors[process_id] = _DurableProcessCursor(
            observed_output_bytes=snapshot.output_total_bytes,
            last_output_time=time.monotonic() if snapshot.output_total_bytes > 0 else None,
        )

    async def start(
        self,
        *,
        executor: LocalShellExecutor,
        lock: asyncio.Lock,
        active_managed_count: Callable[[], int],
        command: str,
        cwd: Path,
        output_byte_limit: int,
        agent_name: str | None,
    ) -> DurableProcessSnapshot:
        store = self._store
        if store is None:
            raise RuntimeError("Durable local processes are not available.")
        session_id = self.session_id_provider() if self.session_id_provider is not None else None
        async with lock:
            durable_capacity = MAX_MANAGED_SHELL_PROCESSES - active_managed_count()
            if durable_capacity <= 0:
                raise RuntimeError(
                    f"at most {MAX_MANAGED_SHELL_PROCESSES} managed shell processes may run at once"
                )
            launch_task = asyncio.create_task(
                asyncio.to_thread(
                    executor.start_durable_process,
                    store,
                    command=command,
                    cwd=cwd,
                    origin_session_id=session_id,
                    agent_name=agent_name,
                    output_byte_limit=output_byte_limit,
                    output_retention_byte_limit=self._output_retention_byte_limit,
                    max_active_processes=durable_capacity,
                ),
                name="fast-agent-durable-process-launch",
            )
            cancelled: asyncio.CancelledError | None = None
            try:
                snapshot = await asyncio.shield(launch_task)
            except asyncio.CancelledError as exc:
                cancelled = exc
                while True:
                    try:
                        snapshot = await asyncio.shield(launch_task)
                    except asyncio.CancelledError:
                        if launch_task.cancelled():
                            raise exc from None
                        continue
                    except Exception as launch_error:
                        raise exc from launch_error
                    break
            self.register(snapshot)
            if cancelled is not None:
                raise cancelled
        return snapshot

    async def settle_launch(
        self,
        snapshot: DurableProcessSnapshot,
        *,
        settle_seconds: float,
    ) -> DurableProcessSnapshot:
        """Watch a new durable process briefly so an immediate exit is reported."""
        store = self._store
        if store is None:
            return snapshot
        deadline = time.monotonic() + settle_seconds
        while durable_status(snapshot) == "running" and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
            snapshot = await asyncio.to_thread(store.get, snapshot.spec.process_id)
        return snapshot

    async def peek_output_tail(self, snapshot: DurableProcessSnapshot) -> str:
        """Return recent output without consuming it, so later polls still report it."""
        store = self._store
        if store is None:
            return ""
        offset = max(snapshot.output_bytes - _BACKGROUND_FAILURE_TAIL_BYTES, 0)
        output = await asyncio.to_thread(
            store.read_output,
            snapshot.spec.process_id,
            stream=DurableProcessStream.COMBINED,
            offset=offset,
            limit=_BACKGROUND_FAILURE_TAIL_BYTES,
        )
        return output.text

    def launch_result(self, snapshot: DurableProcessSnapshot) -> CallToolResult:
        process_id = snapshot.spec.process_id
        status = durable_status(snapshot)
        output_spool_path = (
            str(self._store.directory(process_id)) if self._store is not None else None
        )
        if status == "running":
            status_lines = [
                "Managed background process is still running.",
                (
                    "This durable process remains available across fast-agent invocations. "
                    "Use `process` with action='status' to inspect it or action='stop' "
                    "to request termination."
                ),
            ]
        elif status == "completed":
            status_lines = [
                "Managed background process completed before launch acknowledgement.",
                f"process exit code was {snapshot.status.exit_code}",
            ]
        elif status == "failed":
            status_lines = [
                "Managed background process failed before launch acknowledgement.",
                f"process exit code was {snapshot.status.exit_code}",
            ]
        elif status == "terminated":
            status_lines = ["Managed background process was stopped during launch."]
        else:
            status_lines = ["Managed background process supervisor is unavailable."]
        message = "\n".join(
            [
                status_lines[0],
                "effective_lifecycle: persistent",
                f"process_id: {process_id}",
                f"os_pid: {snapshot.status.child_pid}",
                *(
                    [f"output_spool_path: {output_spool_path}"]
                    if output_spool_path is not None
                    else []
                ),
                *status_lines[1:],
            ]
        )
        return process_result(
            message,
            is_error=status in {"failed", "unavailable"},
            metadata={
                "process_id": process_id,
                "lifecycle": "persistent",
                "process_status": status,
                "process_yield_reason": "background",
                "process_elapsed_seconds": 0.0,
                "os_process_id": snapshot.status.child_pid,
                **_durable_output_metadata(snapshot),
                **(
                    {"exit_code": snapshot.status.exit_code}
                    if snapshot.status.exit_code is not None
                    else {}
                ),
                **(
                    {"output_spool_path": output_spool_path}
                    if output_spool_path is not None
                    else {}
                ),
            },
        )

    async def finalize_launch(
        self,
        snapshot: DurableProcessSnapshot,
        *,
        settle_seconds: float,
    ) -> tuple[DurableProcessSnapshot, str, CallToolResult]:
        """Settle a newly launched durable process and build its initial tool result."""
        settled = await self.settle_launch(snapshot, settle_seconds=settle_seconds)
        result = self.launch_result(settled)
        status = durable_status(settled)
        if status == "failed":
            tail = await self.peek_output_tail(settled)
            if tail:
                prepend_text_content(result, tail.rstrip())
        return settled, status, result

    async def _read_output_delta(
        self,
        process_id: str,
        cursor: _DurableProcessCursor,
        snapshot: DurableProcessSnapshot,
        *,
        running_output_byte_limit: int | None,
        output_preview_limit: int | None = None,
        model_byte_limit: int | None = None,
    ) -> tuple[str, int]:
        store = self._store
        if store is None:
            return "", 0
        offset = cursor.output_offset
        unread_bytes = max(snapshot.output_bytes - offset, 0)
        if unread_bytes == 0:
            cursor.total_output_offset = snapshot.output_total_bytes
            cursor.dropped_output_offset = snapshot.output_dropped_bytes
            return "", 0
        preview = select_output_preview(
            total_bytes=unread_bytes,
            output_byte_limit=min(snapshot.spec.output_byte_limit, MAX_TERMINAL_OUTPUT_BYTE_LIMIT),
            running_byte_limit=(
                running_output_byte_limit if durable_status(snapshot) == "running" else None
            ),
            preview_limit=output_preview_limit,
            model_byte_limit=model_byte_limit,
        )
        if preview.tail_bytes:
            head, tail = await _read_spool_head_tail(
                store,
                process_id,
                DurableProcessStream.COMBINED,
                offset=offset,
                end=snapshot.output_bytes,
                # Decode complete code points before slicing at each preview edge.
                head_bytes=min(unread_bytes, preview.head_bytes + 3),
                tail_bytes=min(unread_bytes, preview.tail_bytes + 3),
            )
            head_blob = head.text.encode("utf-8")
            tail_blob = tail.text.encode("utf-8")[-preview.tail_bytes :]
        else:
            output = await asyncio.to_thread(
                store.read_output,
                process_id,
                stream=DurableProcessStream.COMBINED,
                offset=offset,
                # Read through a possible UTF-8 boundary before capping a prefix.
                limit=min(unread_bytes, preview.head_bytes + 3),
            )
            head_blob = output.text.encode("utf-8")
            tail_blob = b""

        if preview.kind == "complete":
            # Replacement decoding can expand malformed bytes. Don't slice the
            # decoded text back to its original raw length and lose its suffix.
            text = process_output_preview(
                head_blob,
                limit=model_byte_limit if model_byte_limit is not None else len(head_blob),
                total_bytes=len(head_blob),
            )
        elif preview.kind == "prefix":
            text = process_output_preview(
                head_blob,
                limit=preview.head_bytes,
                total_bytes=unread_bytes,
            )
        else:
            head_text = head_blob[: preview.head_bytes].decode("utf-8", errors="ignore")
            tail_text = tail_blob.decode("utf-8", errors="ignore")
            text = (
                (head_text if not head_text or head_text.endswith("\n") else head_text + "\n")
                + format_output_truncation_notice(
                    label="Output",
                    total_bytes=unread_bytes,
                    head_bytes=len(head_text.encode("utf-8")),
                    tail_bytes=len(tail_text.encode("utf-8")),
                    guidance=(
                        (RUNNING_OUTPUT_GUIDANCE if preview.kind == "running" else "")
                        + "Use the process tool with action='read_output' to inspect "
                        "the durable output spool."
                    ),
                )
                + "\n"
                + tail_text
            )
        cursor.output_offset = snapshot.output_bytes
        cursor.total_output_offset = snapshot.output_total_bytes
        cursor.dropped_output_offset = snapshot.output_dropped_bytes
        return text.rstrip("\n"), unread_bytes

    async def _wait_for_poll(
        self,
        store: DurableProcessStore,
        process_id: str,
        cursor: _DurableProcessCursor,
        snapshot: DurableProcessSnapshot,
        *,
        unread_offset: int,
        wait_sec: int,
        wake_on_output: bool,
        debounce_seconds: float,
    ) -> tuple[DurableProcessSnapshot, bool]:
        """Wait for durable completion/deadline, optionally after output settles."""
        observed_bytes = snapshot.output_total_bytes
        deadline = time.monotonic() + wait_sec
        while durable_status(snapshot) == "running":
            now = time.monotonic()
            last_output_time = (
                cursor.last_output_time if cursor.last_output_time is not None else now
            )
            step = compute_poll_wait_step(
                now=now,
                deadline=deadline,
                wake_on_output=wake_on_output,
                pending_output=observed_bytes > unread_offset,
                seconds_since_last_output=max(now - last_output_time, 0.0),
                debounce_seconds=debounce_seconds,
            )
            if step.timeout is None:
                return snapshot, step.woke_on_output

            await asyncio.sleep(min(0.1, step.timeout))
            snapshot = await asyncio.to_thread(store.get, process_id)
            if snapshot.output_total_bytes > observed_bytes:
                cursor.last_output_time = time.monotonic()
            observed_bytes = snapshot.output_total_bytes
            cursor.observed_output_bytes = observed_bytes

        return snapshot, False

    async def poll(
        self,
        process_id: str,
        *,
        wait_sec: int,
        wake_on_output: bool,
        debounce_seconds: float,
        running_output_byte_limit: int | None,
        output_preview_limit: int | None = None,
        model_byte_limit: int | None = None,
    ) -> CallToolResult:
        store = self._store
        cursor = self._cursors.get(process_id)
        if store is None or cursor is None:
            return process_not_found_result(process_id)
        poll_started_at = time.monotonic()
        try:
            snapshot = await asyncio.to_thread(store.get, process_id)
            should_wait = wait_sec > 0 and durable_status(snapshot) == "running"
            output_wake = False
            unread_offset = cursor.total_output_offset
            if snapshot.output_total_bytes > cursor.observed_output_bytes:
                cursor.last_output_time = poll_started_at
            cursor.observed_output_bytes = snapshot.output_total_bytes
            if snapshot.output_total_bytes > unread_offset and cursor.last_output_time is None:
                cursor.last_output_time = poll_started_at
            if should_wait:
                snapshot, output_wake = await self._wait_for_poll(
                    store,
                    process_id,
                    cursor,
                    snapshot,
                    unread_offset=unread_offset,
                    wait_sec=wait_sec,
                    wake_on_output=wake_on_output,
                    debounce_seconds=debounce_seconds,
                )
            output_bytes = max(snapshot.output_total_bytes - unread_offset, 0)
            retained_output_bytes = max(snapshot.output_bytes - cursor.output_offset, 0)
            dropped_output_bytes = max(
                snapshot.output_dropped_bytes - cursor.dropped_output_offset,
                0,
            )
            output, _ = await self._read_output_delta(
                process_id,
                cursor,
                snapshot,
                running_output_byte_limit=running_output_byte_limit,
                output_preview_limit=output_preview_limit,
                model_byte_limit=model_byte_limit,
            )
        except (DurableProcessRecordError, OSError) as exc:
            return text_result(
                f"Error: durable process {process_id!r} could not be read: {exc}",
                is_error=True,
            )

        status = durable_status(snapshot)
        elapsed = durable_elapsed_seconds(snapshot, status=status)
        poll_elapsed_seconds = time.monotonic() - poll_started_at
        seconds_since_last_output = (
            max(time.monotonic() - cursor.last_output_time, 0.0)
            if cursor.last_output_time is not None
            else max(time.time() - snapshot.spec.created_at, 0.0)
        )
        output_observed = bool(snapshot.stdout_total_bytes or snapshot.stderr_total_bytes)
        # The durable spool only accounts bytes, so the byte delta is the exact
        # no-output signal; the preview line count is a lower bound otherwise.
        output_line_count = max(len(output.splitlines()), 1) if output_bytes else 0
        lines = [output] if output else []
        lines.extend(
            [
                f"process_id: {process_id}",
                f"process status: {status}",
                f"elapsed_seconds: {elapsed:.1f}",
            ]
        )
        if snapshot.status.exit_code is not None:
            lines.append(f"process exit code was {snapshot.status.exit_code}")
        elif status == "running":
            lines.append("This durable process remains available across fast-agent invocations.")
        result = process_preview_result(
            "\n".join(lines),
            is_error=status in {"failed", "unavailable"},
            metadata={
                "process_id": process_id,
                "lifecycle": "persistent",
                "process_status": status,
                "process_elapsed_seconds": elapsed,
                "os_process_id": snapshot.status.child_pid,
                "output_line_count": output_line_count,
                "retained_output_bytes_since_last_poll": retained_output_bytes,
                "dropped_output_bytes_since_last_poll": dropped_output_bytes,
                **_durable_output_metadata(snapshot),
                **(
                    {"exit_code": snapshot.status.exit_code}
                    if snapshot.status.exit_code is not None
                    else {}
                ),
            },
        )
        finalize_poll_result(
            result,
            is_running=status == "running",
            output_wake=output_wake,
            waited=should_wait,
            wait_sec=wait_sec,
            wake_on_output=wake_on_output,
            poll_elapsed_seconds=poll_elapsed_seconds,
            output_bytes=output_bytes,
            output_lines=output_line_count,
            seconds_since_last_output=seconds_since_last_output,
            output_observed=output_observed,
        )
        return result

    async def read_output(
        self,
        parsed: MinimalProcessReadOutputArguments,
        *,
        default_output_byte_limit: int,
        model_byte_limit: int | None = None,
    ) -> CallToolResult:
        store = self._store
        if store is None or parsed.process_id not in self._cursors:
            return process_not_found_result(parsed.process_id)
        limit = effective_read_output_limit(
            parsed.limit,
            default_output_byte_limit=default_output_byte_limit,
        )
        try:
            snapshot = await asyncio.to_thread(store.get, parsed.process_id)
            status = durable_status(snapshot)

            def payload(page: DurableProcessOutput | OutputPage) -> dict[str, object]:
                return {
                    "process_id": parsed.process_id,
                    "process_status": status,
                    "retained_output_bytes": (
                        page.total_bytes if isinstance(page, OutputPage) else snapshot.output_bytes
                    ),
                    "dropped_output_bytes": snapshot.output_dropped_bytes,
                    "output_truncated": snapshot.output_dropped_bytes > 0,
                    "offset": page.offset,
                    "next_offset": page.next_offset,
                    "at_end": page.at_end,
                    "content": page.text,
                    **({"match_count": page.match_count} if page.match_count is not None else {}),
                }

            stream = DurableProcessStream.COMBINED
            output: DurableProcessOutput | OutputPage
            if model_byte_limit is None:
                output = await asyncio.to_thread(
                    store.read_output,
                    parsed.process_id,
                    stream=stream,
                    offset=parsed.offset,
                    limit=limit,
                    query=parsed.query,
                )
                rendered = json.dumps(payload(output), indent=2)
            else:
                output, rendered = await asyncio.to_thread(
                    read_output_page,
                    store.output_path(parsed.process_id, stream),
                    offset=parsed.offset,
                    limit=limit,
                    query=parsed.query,
                    model_byte_limit=model_byte_limit,
                    payload=payload,
                )
        except (DurableProcessRecordError, OSError, ValueError) as exc:
            return text_result(
                f"Error: durable process output could not be read: {exc}",
                is_error=True,
            )
        return process_result(
            rendered,
            is_error=False,
            metadata={
                "process_id": parsed.process_id,
                "process_status": status,
                "retained_output_bytes": (
                    output.total_bytes if isinstance(output, OutputPage) else snapshot.output_bytes
                ),
                "retained_output_complete": (
                    status != "running" and snapshot.output_dropped_bytes == 0
                ),
                "dropped_output_bytes": snapshot.output_dropped_bytes,
                "output_truncated": snapshot.output_dropped_bytes > 0,
                "output_read_offset": output.offset,
                "output_read_bytes": output.returned_bytes,
                "output_read_has_more": not output.at_end,
                **(
                    {
                        "output_query": parsed.query,
                        "output_match_count": output.match_count or 0,
                    }
                    if parsed.query is not None
                    else {}
                ),
            },
        )

    async def request_stop(
        self,
        process_id: str,
        *,
        include_unattached: bool,
    ) -> ProcessTerminationOutcome:
        store = self._store
        if store is None or (not include_unattached and process_id not in self._cursors):
            return ProcessTerminationOutcome(
                process_id=process_id,
                state="not_found",
            )
        try:
            snapshot = await asyncio.to_thread(store.get, process_id)
            status = durable_status(snapshot)
            if status == "unavailable":
                return ProcessTerminationOutcome(
                    process_id=process_id,
                    state="unavailable",
                )
            if status != "running":
                return ProcessTerminationOutcome(
                    process_id=process_id,
                    state="already_exited",
                )
            created = await asyncio.to_thread(store.request_stop, process_id)
        except ValueError:
            return ProcessTerminationOutcome(
                process_id=process_id,
                state="not_found",
            )
        except (DurableProcessRecordError, OSError) as exc:
            return ProcessTerminationOutcome(
                process_id=process_id,
                state="termination_failed",
                error=f"durable process {process_id!r} could not be stopped: {exc}",
            )
        return ProcessTerminationOutcome(
            process_id=process_id,
            state="stop_requested" if created else "stop_already_requested",
        )

    async def take_sandbox_output(self, process_id: str) -> StreamText:
        store = self._store
        cursor = self._cursors.get(process_id)
        if store is None or cursor is None:
            return StreamText()
        try:
            snapshot = await asyncio.to_thread(store.get, process_id)
        except (DurableProcessRecordError, OSError):
            return StreamText()
        texts: dict[DurableProcessStream, str] = {}
        truncated = False
        for stream, retained in (
            (DurableProcessStream.STDOUT, snapshot.stdout_bytes),
            (DurableProcessStream.STDERR, snapshot.stderr_bytes),
        ):
            offset = cursor.sandbox_offsets.get(stream, 0)
            texts[stream], stream_truncated = await self._read_stream(
                store, process_id, stream, offset=offset, end=retained
            )
            truncated = truncated or stream_truncated
            cursor.sandbox_offsets[stream] = max(retained, offset)
        # Output past the spool's retention limit is dropped and never reaches sandbox code.
        dropped = snapshot.stdout_dropped_bytes + snapshot.stderr_dropped_bytes
        if dropped > cursor.sandbox_dropped_bytes:
            truncated = True
        cursor.sandbox_dropped_bytes = dropped
        return StreamText(
            stdout=texts[DurableProcessStream.STDOUT],
            stderr=texts[DurableProcessStream.STDERR],
            truncated=truncated,
        )

    @staticmethod
    async def _read_stream(
        store: DurableProcessStore,
        process_id: str,
        stream: DurableProcessStream,
        *,
        offset: int,
        end: int,
    ) -> tuple[str, bool]:
        """Read ``[offset, end)`` of one spool stream, keeping head and tail when it is large."""
        unread = end - offset
        if unread <= 0:
            return "", False
        window = split_output_byte_limit(PTC_STREAM_CHAR_LIMIT)
        if unread <= PTC_STREAM_CHAR_LIMIT:
            output = await asyncio.to_thread(
                store.read_output, process_id, stream=stream, offset=offset, limit=unread
            )
            return output.text, False
        head, tail = await _read_spool_head_tail(
            store,
            process_id,
            stream,
            offset=offset,
            end=end,
            head_bytes=window.head_bytes,
            tail_bytes=window.tail_bytes,
        )
        omitted = unread - window.head_bytes - window.tail_bytes
        return f"{head.text}\n[... {omitted} bytes omitted ...]\n{tail.text}", True
