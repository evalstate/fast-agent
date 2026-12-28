import asyncio

import pytest
from mcp_types import CallToolResult, TextContent, Tool, ToolAnnotations
from rich.cells import cell_len
from rich.console import Console
from rich.live import Live
from rich.text import Text

from fast_agent.config import LoggerSettings, Settings, ToolDisplaySettings
from fast_agent.mcp.common import McpDestination
from fast_agent.mcp.tool_result_metadata import update_tool_result_display_metadata
from fast_agent.ptc.catalog import ToolRoute
from fast_agent.tools.events_tool import build_events_tool
from fast_agent.tools.shell_process import ProcessResultMetadata, process_result
from fast_agent.ui import console
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.display_suppression import suppress_interactive_display

_ROUTE = ToolRoute("mcp", "test__lookup", McpDestination("test", "lookup"))


def _display(settings: ToolDisplaySettings | None = None) -> ConsoleDisplay:
    return ConsoleDisplay(
        Settings(logger=LoggerSettings(tool_display=settings or ToolDisplaySettings()))
    )


def _tool(*, read_only: bool | None = True) -> Tool:
    return Tool(
        name=_ROUTE.name,
        input_schema={"type": "object", "required": ["repo"]},
        annotations=ToolAnnotations(read_only_hint=read_only) if read_only is not None else None,
    )


@pytest.mark.asyncio
async def test_quick_call_separates_arguments_and_results(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=120)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    result = CallToolResult(content=[], structured_content={"items": [{"id": "a"}]})

    with terminal.capture() as output:
        transcript.start(
            _ROUTE,
            _tool(),
            {
                "api_key": "a secret",
                "repo": "a/b",
                "cursor": "opaque cursor",
                "pageToken": "α",
            },
            "call_abcde:ptc-1",
        )
        transcript.finish("call_abcde:ptc-1", result=result, timing_ms=28)

    header, request, response = output.get().splitlines()
    assert "test · lookup · ✓ 28ms · 1 item returned" in header
    assert request.startswith("   in:  repo=a/b")
    assert "api_key=<redacted>" in request
    assert "cursor=<13 chars>" in request
    assert "pageToken=<1 char>" in request
    assert "α" not in output.get()
    assert "a secret" not in output.get()
    assert "opaque cursor" not in output.get()
    assert response == "   out: a"


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [46, 96, 180])
async def test_dense_call_keeps_same_lanes_at_every_width(
    width: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=width)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    with terminal.capture() as output:
        transcript.start(
            _ROUTE,
            _tool(),
            {"repo": "組織/" + "long-name-" * 9, "filters": ["one"], "sort": "id", "limit": 5},
            "call_abcde:ptc-1",
        )
        transcript.finish(
            "call_abcde:ptc-1",
            result=CallToolResult(content=[], structured_content={"items": [{"id": "example"}]}),
            timing_ms=123,
        )

    header, request, response = output.get().splitlines()
    assert "✓ 123ms · 1 item returned" in header
    assert request.startswith("   in:  repo=組織/")
    assert "repo=" not in header
    assert response == "   out: example"
    assert max(map(cell_len, (header, request, response))) <= min(width, 96)


@pytest.mark.asyncio
async def test_dense_call_redraws_live_progress_once(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=120, force_terminal=True, force_interactive=True, color_system=None)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    with Live(
        Text("LIVE PROGRESS"),
        console=terminal,
        auto_refresh=False,
        redirect_stdout=False,
        redirect_stderr=False,
        transient=True,
    ):
        with terminal.capture() as output:
            transcript.start(
                _ROUTE,
                _tool(),
                {"repo": "project/" + "long-name-" * 9, "options": ["one"], "limit": 10},
                "call_abcde:ptc-1",
            )
            transcript.finish(
                "call_abcde:ptc-1",
                result=CallToolResult(
                    content=[], structured_content={"items": [{"id": "example"}]}
                ),
                timing_ms=123,
            )

    rendered = output.get()
    assert rendered.count("LIVE PROGRESS") == 1
    assert rendered.index("repo=project/") < rendered.index("LIVE PROGRESS")


@pytest.mark.asyncio
async def test_slow_call_announces_before_it_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=120)
    monkeypatch.setattr(console, "console", terminal)
    monkeypatch.setattr("fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS", 0)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None

    with terminal.capture() as pending:
        transcript.start(_ROUTE, _tool(), {"repo": "owner/a"}, "call_parent:ptc-2")
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    running, request = pending.get().splitlines()
    assert "◀" in running and "running…" in running
    assert request == "   in:  repo=owner/a"
    with terminal.capture() as completed:
        transcript.finish("call_parent:ptc-2", result=CallToolResult(content=[]), timing_ms=1600)

    (done,) = completed.get().splitlines()
    assert "▶" in done and "✓ 1.60s" in done
    assert "ptc-2" in running and "ptc-2" in done


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("settings", "width", "running_label", "done_label"),
    [
        (ToolDisplaySettings(), 96, "Subscribing to playground/system.heartbeat…", "Subscribed to"),
        (ToolDisplaySettings(), 46, "Subscribing", "Subscribed"),
        (ToolDisplaySettings(arguments="none"), 96, "Running…", "Subscribed to"),
        (ToolDisplaySettings(results="none"), 96, "Subscribing to", "Done"),
    ],
)
async def test_slow_events_activity_keeps_call_id_and_respects_visibility(
    monkeypatch: pytest.MonkeyPatch,
    settings: ToolDisplaySettings,
    width: int,
    running_label: str,
    done_label: str,
) -> None:
    terminal = Console(width=width)
    monkeypatch.setattr(console, "console", terminal)
    monkeypatch.setattr("fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS", 0)
    transcript = _display(settings).ptc_tool_display(None)
    assert transcript is not None
    tool = build_events_tool()
    call_id = "call_parent:ptc-2"
    result = CallToolResult(
        content=[],
        structured_content={
            "id": "test-sub-id",
            "name": "system.heartbeat",
            "server": "playground",
            "wake": True,
            "status": "active",
        },
    )

    with terminal.capture() as output:
        transcript.start(
            ToolRoute("builtin", tool.name),
            tool,
            {"action": "subscribe", "server": "playground", "name": "system.heartbeat"},
            call_id,
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        transcript.finish(call_id, result=result, timing_ms=666)

    running, done, *details = output.get().splitlines()
    assert running_label in running and "◀" in running
    assert done_label in done and "▶" in done and "666ms" in done
    assert running.endswith("call_…:ptc-2") and done.endswith("call_…:ptc-2")
    if settings.arguments == "none":
        assert "system.heartbeat" not in running
    if settings.results == "none":
        assert not details
        assert "system.heartbeat" not in done
    else:
        assert details == ["   ╰─ test-sub-id · wakes on arrival"]
    assert all(cell_len(line) <= width for line in (running, done, *details))


@pytest.mark.asyncio
async def test_events_failure_prints_error_without_generic_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=96)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    tool = build_events_tool()
    with terminal.capture() as output:
        call_id = "call_parent:ptc-1"
        transcript.start(ToolRoute("builtin", tool.name), tool, {"action": "unsubscribe"}, call_id)
        transcript.finish(
            call_id,
            result=CallToolResult(
                is_error=True,
                content=[TextContent(type="text", text="Subscription ID is required.")],
            ),
            timing_ms=3,
        )
    heading, detail = output.get().splitlines()
    assert "events · Failed · 3ms" in heading
    assert detail == "   ╰─ Subscription ID is required."


@pytest.mark.asyncio
async def test_fold_uses_exact_values_and_keeps_failure_with_its_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=120)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    result = CallToolResult(content=[])
    failed = CallToolResult(is_error=True, content=[TextContent(type="text", text="not found")])

    with terminal.capture() as output:
        transcript.start(
            _ROUTE, _tool(), {"repo": "one", "limit": 5, "cursor": None, "tags": ["a"]}, "1"
        )
        transcript.start(_ROUTE, _tool(), {"repo": "two", "limit": 5, "tags": ["b"]}, "2")
        transcript.start(_ROUTE, _tool(), {"repo": "three", "limit": 5, "tags": ["c"]}, "3")
        transcript.start(_ROUTE, _tool(), {"repo": "four", "limit": 5, "tags": ["d"]}, "4")
        transcript.finish("4", result=failed, timing_ms=4)
        transcript.finish("3", result=result, timing_ms=3)
        transcript.finish("2", result=result, timing_ms=2)
        transcript.finish("1", result=result, timing_ms=1)

    header, shared, one, two, failure, rest = output.get().splitlines()
    assert "4 calls" in header and "1 failed" in header
    assert shared.strip() == "shared:  limit=5"
    assert "repo=one" in one and "cursor=null" in one and "tags=[1 item]" in one
    assert "repo=two" in two and "cursor=" not in two and "tags=[1 item]" in two
    assert "repo=four" in failure and "not found" in failure
    assert "1 more call" in rest


@pytest.mark.asyncio
@pytest.mark.parametrize("read_only", [None, False, True])
async def test_serial_calls_and_unannotated_overlaps_stay_individual(
    read_only: bool | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    with terminal.capture() as output:
        transcript.start(_ROUTE, _tool(read_only=read_only), {"repo": "one"}, "1")
        if read_only:
            transcript.finish("1", result=CallToolResult(content=[]), timing_ms=25)
        transcript.start(_ROUTE, _tool(read_only=read_only), {"repo": "two"}, "2")
        if not read_only:
            transcript.finish("1", result=CallToolResult(content=[]), timing_ms=25)
        transcript.finish("2", result=CallToolResult(content=[]), timing_ms=30)

    h1, one, h2, two = output.get().splitlines()
    assert "test · lookup" in h1 and "test · lookup" in h2
    assert one == "   in:  repo=one"
    assert two == "   in:  repo=two"


@pytest.mark.asyncio
async def test_interrupted_call_clears_pending_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    monkeypatch.setattr("fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS", 0)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None

    with terminal.capture() as output:
        transcript.start(_ROUTE, _tool(), {"repo": "one"}, "1")
        transcript.close()
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    header, request = output.get().splitlines()
    assert "cancelled" in header
    assert request == "   in:  repo=one"


@pytest.mark.asyncio
async def test_slow_batch_announces_one_progress_line(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    monkeypatch.setattr("fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS", 0)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    with terminal.capture() as output:
        transcript.start(_ROUTE, _tool(), {"repo": "one"}, "call_parent:ptc-1")
        transcript.start(_ROUTE, _tool(), {"repo": "two"}, "call_parent:ptc-2")
        transcript.finish("call_parent:ptc-2", result=CallToolResult(content=[]), timing_ms=7)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        transcript.finish("call_parent:ptc-1", result=CallToolResult(content=[]), timing_ms=800)

    running, complete, first, second = output.get().splitlines()
    assert "1/2 running…" in running
    assert "2 calls" in complete
    assert "ptc-1" in running and "ptc-1" in complete
    assert "repo=one" in first and "repo=two" in second


@pytest.mark.asyncio
async def test_generic_calls_do_not_fold_across_routes(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    other = ToolRoute("mcp", "test__lookup", McpDestination("other", "lookup"))
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    with terminal.capture() as output:
        transcript.start(_ROUTE, _tool(), {"repo": "one"}, "1")
        transcript.start(other, _tool(), {"repo": "two"}, "2")
        transcript.finish("1", result=CallToolResult(content=[]), timing_ms=10)
        transcript.finish("2", result=CallToolResult(content=[]), timing_ms=12)

    h1, one, h2, two = output.get().splitlines()
    assert "test · lookup" in h1 and "repo=one" in one
    assert "other · lookup" in h2 and "repo=two" in two


@pytest.mark.asyncio
async def test_serial_read_deltas_keep_cursor_opaque_and_failures_self_contained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=96)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    other = ToolRoute("mcp", "test__lookup", McpDestination("other", "lookup"))
    empty = CallToolResult(content=[], structured_content={"items": []})
    failed = CallToolResult(
        content=[TextContent(type="text", text="Invalid cursor\nMore detail")], is_error=True
    )
    filters = {"repo": "owner/a", "limit": 2}
    with terminal.capture() as output:
        for index, (route, args, result) in enumerate(
            [
                (_ROUTE, filters, empty),
                (other, filters, empty),
                (_ROUTE, {**filters, "cursor": "opaque-first"}, empty),
                (_ROUTE, {**filters, "cursor": "opaque-other"}, empty),
                (_ROUTE, {**filters, "cursor": "opaque-other"}, empty),
                (_ROUTE, {**filters, "cursor": "opaque-bad"}, failed),
                (_ROUTE, filters, empty),
            ]
        ):
            transcript.start(route, _tool(), args, str(index))
            transcript.finish(str(index), result=result, timing_ms=25)

    lines = output.get().splitlines()
    inputs = [line.strip() for line in lines if line.lstrip().startswith("in:")]
    assert inputs == [
        "in:  repo=owner/a · limit=2",
        "in:  repo=owner/a · limit=2",
        "in:  Δ cursor=<12 chars>",
        "in:  Δ cursor=<12 chars> (changed)",
        "in:  same args",
        "in:  repo=owner/a · limit=2 · cursor=<10 chars>",
        "in:  repo=owner/a · limit=2",
    ]
    assert "   err: Invalid cursor" in lines
    assert not any("Invalid cursor" in line for line in lines if line.startswith("▎"))
    assert not any("out:" in line or "opaque-" in line for line in lines)
    assert sum("0 items returned" in line for line in lines) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("read_only", [False, True])
async def test_parallel_or_write_calls_cannot_seed_a_serial_delta(
    read_only: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    terminal = Console(width=96)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display(ToolDisplaySettings(aggregate_parallel=False)).ptc_tool_display(None)
    assert transcript is not None
    filters = {"repo": "owner/a", "limit": 2}
    ok = CallToolResult(content=[])

    with terminal.capture() as output:
        transcript.start(_ROUTE, _tool(read_only=read_only), filters, "first")
        transcript.start(_ROUTE, _tool(read_only=read_only), {**filters, "cursor": "two"}, "second")
        transcript.finish("second", result=ok, timing_ms=20)
        transcript.finish("first", result=ok, timing_ms=30)
        transcript.start(
            _ROUTE, _tool(read_only=read_only), {**filters, "cursor": "three"}, "third"
        )
        transcript.finish("third", result=ok, timing_ms=10)
        if not read_only:
            transcript.start(
                _ROUTE, _tool(read_only=False), {**filters, "cursor": "four"}, "fourth"
            )
            transcript.finish("fourth", result=ok, timing_ms=11)

    inputs = [line for line in output.get().splitlines() if "in:" in line]
    assert len(inputs) == (3 if read_only else 4)
    assert all("repo=owner/a" in line for line in inputs)
    assert not any("Δ" in line for line in inputs)


@pytest.mark.asyncio
async def test_response_can_show_two_labels_or_a_count_without_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=96)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None

    with terminal.capture() as output:
        transcript.start(_ROUTE, _tool(), {}, "1")
        transcript.finish(
            "1",
            result=CallToolResult(
                content=[], structured_content={"items": [{"id": "a"}, {"id": "b"}, {"id": "c"}]}
            ),
            timing_ms=12,
        )
        transcript.start(_ROUTE, _tool(), {}, "2")
        transcript.finish(
            "2",
            result=CallToolResult(
                content=[], structured_content={"items": [{"handle": "x", "error": "not found"}]}
            ),
            timing_ms=13,
        )
        transcript.start(_ROUTE, _tool(), {}, "3")
        transcript.finish(
            "3",
            result=CallToolResult(
                content=[], structured_content={"title": "A ticket", "state": "open"}
            ),
            timing_ms=14,
        )

    first, labels, unlabeled, record, record_preview = output.get().splitlines()
    assert "3 items returned" in first
    assert labels == "   out: a · b · +1 more"
    assert "1 item returned" in unlabeled
    assert "state: open" not in record
    assert record_preview == "   out: state: open · A ticket"


def test_full_detail_and_suppressed_transcripts_use_existing_path() -> None:
    assert _display(ToolDisplaySettings(layout="full")).ptc_tool_display(None) is None
    assert _display(ToolDisplaySettings(results="all")).ptc_tool_display(None) is None
    with suppress_interactive_display():
        assert _display().ptc_tool_display(None) is None


def _successful_shell_result(elapsed_seconds: float | None = None) -> CallToolResult:
    metadata: ProcessResultMetadata = {"process_status": "completed", "exit_code": 0}
    if elapsed_seconds is not None:
        metadata["process_elapsed_seconds"] = elapsed_seconds
    result = process_result("process exit code was 0", is_error=False, metadata=metadata)
    update_tool_result_display_metadata(result, {"exit_code": 0})
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("process_elapsed_seconds", [0.12, 1.2])
async def test_ptc_shell_group_announces_pending_count_and_keeps_identified_result(
    monkeypatch: pytest.MonkeyPatch, process_elapsed_seconds: float
) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    slow_threshold = "fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS"

    def show_result(_result: CallToolResult, _timing_ms: float) -> None:
        terminal.print("normal result")

    with terminal.capture() as output:
        monkeypatch.setattr(slow_threshold, 0)
        for call_id in ("fast-1", "fast-2", "call_parent:ptc-3"):
            assert transcript.start_shell(call_id)
        result = _successful_shell_result()
        monkeypatch.setattr(slow_threshold, 0.6)
        transcript.finish_shell(
            "fast-1", result=result, cancelled=False, timing_ms=135, show_result=show_result
        )
        transcript.finish_shell(
            "fast-2", result=result, cancelled=False, timing_ms=230, show_result=show_result
        )
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        transcript.finish_shell(
            "call_parent:ptc-3",
            result=_successful_shell_result(process_elapsed_seconds),
            cancelled=False,
            timing_ms=1200,
            show_result=show_result,
        )

    running, slow_result, summary = output.get().splitlines()
    assert "bash · 1/3 running… · id: call_…:ptc-3" in running
    assert slow_result == "normal result"
    assert "2× bash · exited 0 · 135ms–230ms each" in summary


@pytest.mark.asyncio
async def test_ptc_shell_launch_queue_does_not_count_toward_fast_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None

    def show_result(_result: CallToolResult, _timing_ms: float) -> None:
        terminal.print("individual exit")

    with terminal.capture() as output:
        for call_id in ("queued-1", "queued-2", "slow"):
            assert transcript.start_shell(call_id)
        for call_id, process_seconds in (("queued-1", 0.025), ("queued-2", 0.080), ("slow", 1.2)):
            transcript.finish_shell(
                call_id,
                result=_successful_shell_result(process_seconds),
                cancelled=False,
                timing_ms=4800,
                show_result=show_result,
            )

    individual, summary = output.get().splitlines()
    assert individual == "individual exit"
    assert "2× bash · exited 0 · 25ms–80ms each" in summary


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_ids", "status"),
    [
        (("call_parent:ptc-1",), "running… · id: call_…:ptc-1"),
        (("call_parent:ptc-1", "call_parent:ptc-2"), "2/2 running…"),
    ],
)
async def test_ptc_shell_running_row_identifies_only_a_lone_pending_call(
    monkeypatch: pytest.MonkeyPatch, call_ids: tuple[str, ...], status: str
) -> None:
    terminal = Console(width=52)
    monkeypatch.setattr(console, "console", terminal)
    monkeypatch.setattr("fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS", 0)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    with terminal.capture() as output:
        for call_id in call_ids:
            assert transcript.start_shell(call_id)
        await asyncio.sleep(0)
        await asyncio.sleep(0)
    transcript.close()

    (running,) = output.get().splitlines()
    assert running.endswith(f"bash · {status}")


@pytest.mark.asyncio
async def test_ptc_shell_does_not_fold_unknown_or_cancelled_outcomes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    # An output line that looks like success is not authoritative.
    unknown = CallToolResult(content=[TextContent(type="text", text="process exit code was 0")])

    def show_result(result: CallToolResult, _timing_ms: float) -> None:
        assert result is unknown
        terminal.print("normal result")

    with terminal.capture() as output:
        assert transcript.start_shell("call_parent:ptc-1")
        assert transcript.start_shell("call_parent:ptc-2")
        transcript.finish_shell(
            "call_parent:ptc-1",
            result=unknown,
            cancelled=False,
            timing_ms=5,
            show_result=show_result,
        )
        transcript.finish_shell(
            "call_parent:ptc-2", result=None, cancelled=True, timing_ms=5, show_result=show_result
        )

    normal, cancelled = output.get().splitlines()
    assert normal == "normal result"
    assert "bash · cancelled" in cancelled and "ptc-2" in cancelled


@pytest.mark.asyncio
async def test_ptc_shell_does_not_fold_serial_calls(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None

    def show_result(_result: CallToolResult, _timing_ms: float) -> None:
        pytest.fail("fast shell success should not use the ordinary renderer")

    with terminal.capture() as output:
        for call_id in ("first", "second"):
            assert transcript.start_shell(call_id)
            transcript.finish_shell(
                call_id,
                result=_successful_shell_result(),
                cancelled=False,
                timing_ms=150,
                show_result=show_result,
            )

    rows = output.get().splitlines()
    assert len(rows) == 2
    assert all("bash · exit code 0 · 150ms" in row for row in rows)


@pytest.mark.asyncio
async def test_ptc_shell_close_preserves_finished_calls_and_cancels_timer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None
    threshold = "fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS"

    def show_result(_result: CallToolResult, _timing_ms: float) -> None:
        pytest.fail("fast shell success should not use the ordinary renderer")

    with terminal.capture() as output:
        monkeypatch.setattr(threshold, 0)
        assert transcript.start_shell("call_parent:ptc-1")
        assert transcript.start_shell("call_parent:ptc-2")
        monkeypatch.setattr(threshold, 0.6)
        transcript.finish_shell(
            "call_parent:ptc-1",
            result=_successful_shell_result(),
            cancelled=False,
            timing_ms=150,
            show_result=show_result,
        )
        transcript.close()
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    cancelled, summary = output.get().splitlines()
    assert "bash · cancelled" in cancelled and "ptc-2" in cancelled
    assert "bash · exit code 0 · 150ms" in summary


def test_ptc_shell_respects_parallel_aggregation_preference() -> None:
    transcript = _display(ToolDisplaySettings(aggregate_parallel=False)).ptc_tool_display(None)
    assert transcript is not None
    assert not transcript.start_shell("call_parent:ptc-1")


@pytest.mark.asyncio
async def test_ptc_slow_running_announcement_suppressed_while_modal_paused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.ui.progress_display import progress_display

    terminal = Console(width=120)
    monkeypatch.setattr(console, "console", terminal)
    monkeypatch.setattr("fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS", 0)
    transcript = _display().ptc_tool_display(None)
    assert transcript is not None

    with terminal.capture() as pending:
        with progress_display.paused():
            assert progress_display.is_modal_paused is True
            transcript.start(_ROUTE, _tool(), {"repo": "owner/a"}, "call_parent:ptc-1")
            await asyncio.sleep(0)
            await asyncio.sleep(0)

    assert pending.get() == ""

    with terminal.capture() as completed:
        transcript.finish(
            "call_parent:ptc-1",
            result=CallToolResult(content=[TextContent(type="text", text="done")]),
            timing_ms=250,
        )

    rendered = completed.get()
    assert "running…" not in rendered
    assert "250ms" in rendered
