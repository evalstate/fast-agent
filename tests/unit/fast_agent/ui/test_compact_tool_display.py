import io

import pytest
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    TextContent,
)
from pygments.token import Keyword
from rich.cells import cell_len
from rich.console import Console, Group
from rich.syntax import Syntax
from typer._click.utils import strip_ansi

from fast_agent.config import LoggerSettings, Settings, ShellSettings, ToolDisplaySettings
from fast_agent.constants import FAST_AGENT_SHELL_PROCESS_METADATA
from fast_agent.mcp.tool_result_metadata import update_tool_result_display_metadata
from fast_agent.ptc.search import ToolSearchResult, ToolSearchSourceResult
from fast_agent.types import PromptMessageExtended
from fast_agent.ui import console
from fast_agent.ui.console_display import ConsoleDisplay
from fast_agent.ui.history_actions import display_history_turn
from fast_agent.ui.progress_display import progress_display
from fast_agent.ui.streaming.display import StreamingMessageHandle


def _display(
    *,
    tool_display: ToolDisplaySettings | None = None,
    output_lines: int = 5,
) -> ConsoleDisplay:
    return ConsoleDisplay(
        Settings(
            logger=LoggerSettings(tool_display=tool_display or ToolDisplaySettings()),
            shell_execution=ShellSettings(output_display_lines=output_lines),
        )
    )


def test_compact_is_default_and_full_remains_available() -> None:
    settings = ToolDisplaySettings()

    assert settings.layout == "compact"
    assert settings.arguments == "auto"
    assert settings.results == "auto"
    assert not settings.show_successful_file_reads
    assert settings.stream_edit_previews == "primary"
    assert settings.aggregate_parallel


def test_compact_mcp_call_shows_arguments_and_hides_successful_result() -> None:
    display = _display()
    result = CallToolResult(
        content=[TextContent(type="text", text="large result body")],
        is_error=False,
    )

    with console.console.capture() as capture:
        display.show_tool_call(
            "huggingface__hf_fs",
            {"path": "datasets/example"},
            name="agent",
            source_label="MCP",
            server_name="huggingface",
            tool_call_id="call_abcdef0123456789",
        )
        display.show_tool_result(
            result,
            name="agent",
            tool_name="huggingface__hf_fs",
            source_label="MCP",
            server_name="huggingface",
            timing_ms=12_000,
            tool_call_id="call_abcdef0123456789",
        )

    rendered = " ".join(capture.get().split())
    assert "▎◀ agent tool (MCP) huggingface hf_fs · id: call_…456789" in rendered
    assert (
        "▎▶ agent tool (MCP) huggingface hf_fs · text (17 chars) · 12.0s · id: call_…456789"
    ) in rendered
    assert "datasets/example" in rendered
    assert "large result body" not in rendered


def test_compact_search_always_places_the_query_above_its_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=95)
    monkeypatch.setattr(console, "console", terminal)
    with terminal.capture() as capture:
        _display().show_tool_search(
            {"query": "list models", "server": "huggingface", "limit": 1},
            ToolSearchResult(
                "async def hf_models_list(author: str): ...",
                "1 of 3 matches",
                "huggingface__hf_models_list",
                sources=(
                    ToolSearchSourceResult("huggingface", 1, 3, "huggingface__hf_models_list"),
                ),
            ),
            tool_call_id="call_abcdef0123456789:ptc-1",
        )

    assert capture.get().splitlines() == [
        "▎▶ tool search  “list models”  @huggingface",
        "   ╰─ huggingface · 1 of 3 matches → hf_models_list",
    ]


def test_compact_search_long_query_does_not_change_single_source_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=160)
    monkeypatch.setattr(console, "console", terminal)
    with terminal.capture() as capture:
        _display().show_tool_search(
            {"query": "Hugging Face hub API HTTP request " * 5},
            ToolSearchResult(
                "not rendered",
                "5 of 50 matches",
                "huggingface_co__hf_docs_search",
                already_shown=1,
                sources=(
                    ToolSearchSourceResult(
                        "huggingface_co", 5, 50, "huggingface_co__hf_docs_search"
                    ),
                ),
            ),
        )

    query, outcome = capture.get().splitlines()
    assert query.startswith("▎▶ tool search  “Hugging Face hub API HTTP request")
    assert query.endswith("…") and cell_len(query) <= 96
    assert outcome == "   ╰─ huggingface_co · 5 of 50 matches → hf_docs_search · 1 already shown"


def test_compact_search_fits_a_narrow_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=42)
    monkeypatch.setattr(console, "console", terminal)
    with terminal.capture() as capture:
        _display().show_tool_search(
            {"query": "検索についての長い入力\n" * 6},
            ToolSearchResult("not rendered", "no matches"),
        )

    query_row, result_row = capture.get().splitlines()
    assert "検索" in query_row
    assert "…" in query_row
    assert cell_len(query_row) <= terminal.width
    assert result_row == "   ╰─ no matches"


def test_compact_search_groups_returned_matches_by_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = Console(width=170)
    monkeypatch.setattr(console, "console", terminal)
    with terminal.capture() as capture:
        _display().show_tool_search(
            {"query": "list repository files " * 6},
            ToolSearchResult(
                "not rendered",
                "4 of 7 matches",
                "github__list_files",
                1,
                (
                    ToolSearchSourceResult("github", 3, 5, "github__list_files"),
                    ToolSearchSourceResult("huggingface", 1, 2, "huggingface__hf_repo_list_files"),
                ),
            ),
        )

    query, summary, github, hf = capture.get().splitlines()
    assert "list repository files" in query and "…" in query
    assert summary == "   ├─ 4 of 7 matches · 1 already shown"
    assert github == "   ├─ github · 3 of 5 matches → list_files"
    assert hf == "   ╰─ huggingface · 1 of 2 matches → hf_repo_list_files"
    assert max(map(cell_len, (query, summary, github, hf))) <= 96


@pytest.mark.parametrize(
    ("settings", "visible", "hidden"),
    [
        (ToolDisplaySettings(arguments="none"), "1 match", "look it up"),
        (ToolDisplaySettings(results="none"), "look it up", "1 match"),
        (ToolDisplaySettings(results="all"), "async def lookup(", "· 1 match"),
        (ToolDisplaySettings(layout="full"), "async def lookup(", "· 1 match"),
    ],
)
def test_search_display_respects_detail_settings(
    settings: ToolDisplaySettings, visible: str, hidden: str
) -> None:
    with console.console.capture() as capture:
        _display(tool_display=settings).show_tool_search(
            {"query": "look it up"},
            ToolSearchResult("async def lookup(): ...", "1 match", "lookup"),
        )

    assert visible in capture.get()
    assert hidden not in capture.get()


def test_compact_result_previews_recognized_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = Console(width=100)
    monkeypatch.setattr(console, "console", terminal)
    result = CallToolResult(
        content=[TextContent(type="text", text="verbose fallback")],
        structured_content={
            "result": {
                "models": [
                    {"id": "org/atlas-small", "description": "not part of the preview"},
                    {"id": "org/atlas-base"},
                    {"id": "org/atlas-large"},
                ],
                "total": 10,
            }
        },
    )
    with terminal.capture() as capture:
        _display().show_tool_result(result, tool_name="hf_models_list", timing_ms=182)

    header, preview = capture.get().splitlines()
    assert "3 models returned" in header
    assert "182ms" in header
    assert preview == "  org/atlas-small · org/atlas-base · +1 more"
    assert (
        result.structured_content is not None and result.structured_content["result"]["total"] == 10
    )
    assert isinstance(result.content[0], TextContent)
    assert result.content[0].text == "verbose fallback"


@pytest.mark.parametrize(
    ("settings", "visible", "hidden"),
    [
        (ToolDisplaySettings(), "state: open", '"priority"'),
        (ToolDisplaySettings(results="none"), "text (", "Billing question"),
        (ToolDisplaySettings(results="all"), '"priority"', "state: open"),
    ],
)
def test_compact_result_previews_json_records_only_in_auto(
    settings: ToolDisplaySettings, visible: str, hidden: str
) -> None:
    result = CallToolResult(
        content=[
            TextContent(
                type="text", text='{"title": "Billing question", "state": "open", "priority": 2}'
            )
        ]
    )
    with console.console.capture() as capture:
        _display(tool_display=settings).show_tool_result(result, tool_name="ticket")

    assert visible in capture.get()
    assert hidden not in capture.get()


def test_unknown_json_shape_keeps_generic_result_summary() -> None:
    result = CallToolResult(
        content=[TextContent(type="text", text='{"values": [1, 2, 3], "cost": 100}')]
    )
    with console.console.capture() as capture:
        _display().show_tool_result(result, tool_name="metrics")

    assert "text (" in capture.get()
    assert '"values"' not in capture.get()


def test_compact_generic_arguments_use_six_unwrapped_rows_with_truncation() -> None:
    original_console = console.console
    output = io.StringIO()
    console.console = Console(
        file=output,
        force_terminal=True,
        color_system="standard",
        width=36,
    )
    try:
        _display().show_tool_call(
            "lookup",
            {
                "emoji": "日本語",
                "long_value": "x" * 100,
                "first": 1,
                "second": 2,
                "third": 3,
                "fourth": 4,
            },
        )
    finally:
        console.console = original_console

    lines = strip_ansi(output.getvalue()).splitlines()
    assert len(lines) == 7
    assert "日本語" in lines[2]
    assert '"long_value"' in lines[3]
    assert "x" * 100 not in output.getvalue()
    assert lines[-1].strip() == "…"


def test_compact_argument_policies_hide_all_bodies_or_show_all_arguments() -> None:
    hidden = _display(tool_display=ToolDisplaySettings(arguments="none"))
    shown = _display(tool_display=ToolDisplaySettings(arguments="all"))
    values = {f"key_{index}": index for index in range(8)}

    with console.console.capture() as capture:
        hidden.show_tool_call("lookup", {"query": "hidden"})
        hidden.show_tool_call(
            "Bash",
            {"command": "hidden shell command"},
            metadata={"variant": "shell", "command": "hidden shell command"},
        )
        shown.show_tool_call("lookup", values)

    rendered = capture.get()
    assert "hidden" not in rendered
    assert "key_0" in rendered
    assert "key_7" in rendered


def test_compact_auto_redacts_nested_credentials_without_hiding_similar_keys() -> None:
    automatic = _display()
    shown = _display(tool_display=ToolDisplaySettings(arguments="all"))
    arguments = {
        "api_key": "auto-secret",
        "token_count": 42,
        "nested": {"Authorization": "Bearer nested-secret"},
    }

    with console.console.capture() as capture:
        automatic.show_tool_call("lookup", arguments)
        shown.show_tool_call("lookup", arguments)

    automatic_output, shown_output = capture.get().split("▎◀ tool lookup")[1:]
    assert automatic_output.count("[REDACTED]") == 2
    assert "auto-secret" not in automatic_output
    assert "nested-secret" not in automatic_output
    assert "token_count" in automatic_output
    assert "42" in automatic_output
    assert "auto-secret" in shown_output
    assert "nested-secret" in shown_output


def test_compact_file_reads_hide_all_successes_and_show_error_summary() -> None:
    display = _display(output_lines=2)
    complete = CallToolResult(
        content=[TextContent(type="text", text="one\ntwo")],
        is_error=False,
    )
    partial = CallToolResult(
        content=[TextContent(type="text", text="one\ntwo\nthree\nfour\nfive")],
        is_error=False,
    )
    error = CallToolResult(
        content=[TextContent(type="text", text="Permission denied")],
        is_error=True,
    )
    for result in (complete, partial, error):
        update_tool_result_display_metadata(
            result,
            {
                "read_text_file_path": "llm/sampling_converter.py",
                "read_text_file_line": 90,
                "read_text_file_limit": 60,
            },
        )

    with console.console.capture() as capture:
        display.show_tool_call(
            "read_text_file",
            {"path": "llm/sampling_converter.py", "line": 90, "limit": 60},
            name="dev",
        )
        display.show_tool_result(complete, name="dev", tool_name="read_text_file")
        display.show_tool_result(partial, name="dev", tool_name="read_text_file")
        display.show_tool_result(error, name="dev", tool_name="read_text_file")

    rendered = capture.get()
    assert rendered.count("file read") == 1
    assert "sampling_converter.py" not in rendered
    assert "ERROR" in rendered
    assert "Permission denied" not in rendered
    assert "\none\n" not in rendered


def test_compact_shell_collapses_result_to_inverse_exit_summary() -> None:
    display = _display()
    result = CallToolResult(
        content=[TextContent(type="text", text="lint passed\nprocess exit code was 0")],
        is_error=False,
    )
    update_tool_result_display_metadata(result, {"output_line_count": 1})

    with console.console.capture() as capture:
        display.show_tool_call(
            "Bash",
            {"command": "uv run scripts/lint.py"},
            name="dev",
            metadata={
                "variant": "shell",
                "command": "uv run scripts/lint.py",
                "shell_name": "bash",
                "shell_path": "/bin/bash",
                "idle_yield_seconds": 10,
                "foreground_yield_seconds": 30,
            },
            tool_call_id="call_abcdef0123456789",
        )
        display.show_tool_result(
            result,
            name="dev",
            tool_name="Bash",
            tool_call_id="call_abcdef0123456789",
        )

    rendered = " ".join(capture.get().split())
    assert ("▎◀ dev bash (/bin/bash) | yield 10s idle / 30s total · id: call_…456789") in rendered
    assert "uv run scripts/lint.py" in rendered
    assert "lint passed" not in rendered
    assert "text only" not in rendered
    assert "▎▶ dev bash" not in rendered
    assert "exit code 0" in rendered
    assert "process exit code was 0" not in rendered

    command_lines = [
        line for line in capture.get().splitlines() if "uv run scripts/lint.py" in line
    ]
    assert [line.strip() for line in command_lines] == ["uv run scripts/lint.py"]


def test_compact_metadata_code_tool_uses_specialized_preview() -> None:
    display = _display()

    with console.console.capture() as capture:
        display.show_tool_call(
            "run_code",
            {"source": "print('hello')", "label": "example"},
            metadata={"variant": "code", "code_arg": "source", "language": "python"},
        )

    rendered = capture.get()
    assert "print('hello')" in rendered
    assert '"source"' not in rendered


def test_compact_write_text_file_uses_path_labelled_limited_code_preview() -> None:
    display = ConsoleDisplay(Settings(logger=LoggerSettings(apply_patch_preview_max_lines=2)))

    with console.console.capture() as capture:
        display.show_tool_call(
            "write_text_file",
            {
                "path": "/tmp/plane/README.md",
                "content": "# Heading\nvisible\nomitted\n",
            },
        )

    rendered = capture.get()
    assert "path:" in rendered
    assert "plane/README.md" in rendered
    assert "# Heading" in rendered
    assert "visible" in rendered
    assert "omitted" not in rendered
    assert "(+1 more line)" in rendered
    assert '"content"' not in rendered


def test_compact_write_text_file_arguments_all_shows_complete_code() -> None:
    display = ConsoleDisplay(
        Settings(
            logger=LoggerSettings(
                apply_patch_preview_max_lines=1,
                tool_display=ToolDisplaySettings(arguments="all"),
            )
        )
    )

    with console.console.capture() as capture:
        display.show_tool_call(
            "write_text_file",
            {
                "path": "example.py",
                "content": "first = 1\nsecond = 2\n",
            },
        )

    rendered = capture.get()
    assert "example.py" in rendered
    assert "first = 1" in rendered
    assert "second = 2" in rendered
    assert "more line" not in rendered


def test_compact_background_shell_result_identifies_started_process() -> None:
    display = _display()
    result = CallToolResult(
        content=[
            TextContent(
                type="text",
                text=(
                    "effective_lifecycle: persistent\n"
                    "Managed background process is still running.\n"
                    "process_id: process-7\n"
                    "elapsed_seconds: 0.1\n"
                    "Use process to inspect it."
                ),
            )
        ],
        is_error=False,
        meta={
            FAST_AGENT_SHELL_PROCESS_METADATA: {
                "process_id": "process-7",
                "lifecycle": "persistent",
                "process_status": "running",
                "process_yield_reason": "background",
            }
        },
    )

    with console.console.capture() as capture:
        display.show_tool_result(
            result,
            name="dev",
            tool_name="Bash",
            timing_ms=71,
            tool_call_id="call_abcdef0123456789",
        )

    rendered = " ".join(capture.get().split())
    assert "▎▶ dev bash · started process-7 · 71ms · id: call_…456789" in rendered
    assert "text only" not in rendered
    assert "effective_lifecycle" not in rendered
    assert "Use process" not in rendered


def test_shell_heredoc_uses_language_block_for_static_output_file() -> None:
    display = _display()
    command = (
        "cat > example.py <<'PY'\n"
        "from pathlib import Path\n"
        "print(Path.cwd())\n"
        "PY\n"
        "python example.py"
    )

    content = display._tool_display._shell_tool_call_content(
        command=command,
        tool_args={"command": command},
        metadata={"shell_name": "bash", "shell_path": "/bin/bash"},
    )

    assert isinstance(content, Group)
    syntaxes = [renderable for renderable in content.renderables if isinstance(renderable, Syntax)]
    lexer_names: list[str] = []
    for syntax in syntaxes:
        lexer = syntax.lexer
        assert lexer is not None
        lexer_name = lexer.name
        assert isinstance(lexer_name, str)
        lexer_names.append(lexer_name)
    assert lexer_names == [
        "Bash",
        "Python",
        "Bash",
    ]


def test_shell_heredoc_uses_language_block_for_direct_interpreter() -> None:
    display = _display()
    command = "python - <<'PY'\nprint('hello')\nPY\nrm -rf /tmp/example"

    content = display._tool_display._shell_tool_call_content(
        command=command,
        tool_args={"command": command},
        metadata={"shell_name": "bash", "shell_path": "/bin/bash"},
    )

    assert isinstance(content, Group)
    syntaxes = [renderable for renderable in content.renderables if isinstance(renderable, Syntax)]
    assert [syntax._lexer for syntax in syntaxes] == ["bash", "python", "bash"]


def test_shell_tool_call_highlights_powershell_here_string_stdin() -> None:
    display = _display()
    command = '@"\r\nimport pathlib\r\n"@ | python.exe -'
    content = display._tool_display._shell_tool_call_content(
        command=command,
        tool_args={"command": command},
        metadata={"shell_name": "pwsh"},
    )

    assert isinstance(content, Syntax)
    assert content.code == command
    assert content.lexer is not None
    assert (Keyword.Namespace, "import") in list(content.lexer.get_tokens(content.code))


def test_compact_completed_process_collapses_to_exit_summary() -> None:
    display = _display()
    result = CallToolResult(
        content=[
            TextContent(
                type="text",
                text=(
                    "background process started\n"
                    "background process completed\n"
                    "process_id: process-5\n"
                    "process exit code was 0\n"
                    "output_activity: 2 lines / 56 bytes since last poll"
                ),
            )
        ],
        is_error=False,
        meta={
            FAST_AGENT_SHELL_PROCESS_METADATA: {
                "process_id": "process-5",
                "process_status": "completed",
                "output_line_count": 2,
            }
        },
    )

    with console.console.capture() as capture:
        display.show_tool_result(
            result,
            name="dev",
            tool_name="Process",
            tool_call_id="call_abcdef0123456789",
        )

    rendered = " ".join(capture.get().split())
    assert "▎· exit code 0 · 2 lines · id: call_…456789" in rendered
    assert "▎▶ dev process" not in rendered
    assert "background process started" not in rendered
    assert "output_activity" not in rendered


def test_full_layout_preserves_detailed_generic_bodies() -> None:
    display = _display(tool_display=ToolDisplaySettings(layout="full"))
    result = CallToolResult(
        content=[TextContent(type="text", text="result body")],
        is_error=False,
    )

    with console.console.capture() as capture:
        display.show_tool_call("lookup", {"query": "needle"}, name="dev")
        display.show_tool_result(result, name="dev", tool_name="lookup")

    rendered = capture.get()
    assert "needle" in rendered
    assert "result body" in rendered


def test_primary_edit_preview_streaming_is_on_only_for_default_agent() -> None:
    display = _display()
    progress_display.set_default_agent_name("main")
    try:
        with display.streaming_assistant_message(name="main") as main_handle:
            assert isinstance(main_handle, StreamingMessageHandle)
            assert main_handle._segment_assembler._stream_edit_previews
        with display.streaming_assistant_message(name="child") as child_handle:
            assert isinstance(child_handle, StreamingMessageHandle)
            assert not child_handle._segment_assembler._stream_edit_previews
    finally:
        progress_display.set_default_agent_name(None)


@pytest.mark.asyncio
async def test_history_review_forces_full_tool_bodies() -> None:
    config = Settings(logger=LoggerSettings(tool_display=ToolDisplaySettings(layout="compact")))
    text_tail = "history-text-tail"
    structured_tail = "structured-history-tail"
    turn = [
        PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "call_history_1": CallToolRequest(
                    method="tools/call",
                    params=CallToolRequestParams(
                        name="lookup",
                        arguments={"query": "history needle"},
                    ),
                )
            },
        ),
        PromptMessageExtended(
            role="user",
            content=[],
            tool_results={
                "call_history_1": CallToolResult(
                    content=[
                        TextContent(
                            type="text",
                            text=f"history text content body {'x' * 2000} {text_tail}",
                        )
                    ],
                    structured_content={
                        "records": [
                            {
                                "id": "structured-history-record",
                                "detail": f"{'y' * 2000} {structured_tail}",
                            }
                        ],
                    },
                    is_error=False,
                )
            },
        ),
    ]

    with console.console.capture() as capture:
        await display_history_turn("dev", turn, config=config)

    rendered = capture.get()
    assert "history needle" in rendered
    assert "history text content body" in rendered
    assert text_tail in rendered
    assert "■ structured content" in rendered
    assert rendered.count("structured-history-record") == 1
    assert structured_tail in rendered


def test_compact_exec_sandbox_uses_python_sandbox_pill_and_short_rules() -> None:
    display = _display()
    result = CallToolResult(
        content=[TextContent(type="text", text="Script completed in 0.12s")],
        is_error=False,
    )

    with console.console.capture() as capture:
        display.show_tool_call(
            "exec_sandbox",
            {"code": "print(42)"},
            name="dev",
            metadata={"variant": "code", "code_arg": "code", "language": "python"},
            tool_call_id="call_abcdef0123456789",
        )
        display.show_tool_result(
            result,
            name="dev",
            tool_name="exec_sandbox",
            tool_call_id="call_abcdef0123456789",
            timing_ms=120.0,
        )

    lines = capture.get().splitlines()
    assert any(
        "▎◀ dev" in line and " python (sandbox) " in line and "id: call_…456789" in line
        for line in lines
    )
    assert any("print(42)" in line for line in lines)
    assert any(line == "─" * 36 for line in lines)
    assert any(
        line.startswith(
            "▎▶ dev  python (sandbox) result  text (25 chars) · 120ms · id: call_…456789"
        )
        for line in lines
    )


def test_compact_exec_sandbox_omits_default_agent_name() -> None:
    display = _display()
    result = CallToolResult(
        content=[TextContent(type="text", text="ok")],
        is_error=False,
    )
    shell_result = CallToolResult(
        content=[TextContent(type="text", text="ok\nprocess exit code was 0")],
        is_error=False,
    )
    update_tool_result_display_metadata(shell_result, {"output_line_count": 3})
    previous = progress_display.default_agent_name
    progress_display.set_default_agent_name("agent")
    try:
        with console.console.capture() as capture:
            display.show_tool_call(
                "exec_sandbox",
                {"code": "print(1)"},
                name="agent",
                metadata={"variant": "code", "code_arg": "code", "language": "python"},
                tool_call_id="call_abcdef0123456789",
            )
            display.show_tool_call(
                "Bash",
                {"command": "ls"},
                name="agent",
                metadata={"variant": "shell", "command": "ls", "shell_name": "bash"},
                tool_call_id="call_abcdef0123456789:ptc-1",
            )
            display.show_tool_result(
                shell_result,
                name="agent",
                tool_name="Bash",
                tool_call_id="call_abcdef0123456789:ptc-1",
                timing_ms=3080.0,
            )
            display.show_tool_result(
                result,
                name="agent",
                tool_name="exec_sandbox",
                tool_call_id="call_abcdef0123456789",
                timing_ms=150.0,
            )
    finally:
        progress_display.set_default_agent_name(previous)

    lines = capture.get().splitlines()
    assert any(line.startswith("▎◀  python (sandbox)  id: call_…456789") for line in lines)
    assert any(line == "─" * 36 for line in lines)
    assert any(line.startswith("▎◀ bash · id:") for line in lines)
    assert any("▎· exit code 0 · 3 lines · 3.08s · id:" in line for line in lines)
    assert any(
        line.startswith("▎▶  python (sandbox) result  text (2 chars) · 150ms · id: call_…456789")
        for line in lines
    )
    assert not any("agent" in line for line in lines)


def test_compact_write_text_file_frames_header_closer_group_python_and_result() -> None:
    display = _display()
    py_with_heredoc = 'async def run():\n    await shell(command="""echo one\necho two""")\n'
    result = CallToolResult(
        content=[TextContent(type="text", text="wrote file")],
        is_error=False,
    )

    with console.console.capture() as capture:
        display.show_tool_call(
            "write_text_file",
            {"path": "scripts/deploy.py", "content": py_with_heredoc},
            name="dev",
            tool_call_id="call_abcdef0123456789",
        )
        display.show_tool_result(
            result,
            name="dev",
            tool_name="write_text_file",
            tool_call_id="call_abcdef0123456789",
        )

    lines = capture.get().splitlines()
    assert any("▎◀ dev" in line and " python (write_text_file) " in line for line in lines)
    assert any("path: scripts/deploy.py" in line for line in lines)
    assert any("echo one" in line for line in lines)
    assert any(line == "─" * 36 for line in lines)
    assert any("▎▶ dev file write" in line for line in lines)


def test_edit_file_preview_header_uses_bold_white_style() -> None:
    from fast_agent.ui.apply_patch_preview import style_apply_patch_preview_text

    styled = style_apply_patch_preview_text(
        "edit_file preview: src/app.py (+1 -1)\n@@ -1 +1 @@\n-old\n+new",
        default_style="dim",
    )
    first_line_spans = [span for span in styled.spans if span.start == 0]
    assert any(span.style == "bold white" for span in first_line_spans)
