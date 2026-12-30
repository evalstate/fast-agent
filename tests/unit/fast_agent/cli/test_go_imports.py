"""Basic go startup must not load unused network clients."""

from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path


def test_passthrough_go_defers_unused_network_clients(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from typer.testing import CliRunner
from fast_agent.cli.main import app

result = CliRunner().invoke(
    app, ['go', '--model', 'passthrough', '--no-home', '--message', 'import-smoke']
)
assert result.exit_code == 0, (result.output, result.exception)
assert 'import-smoke' in result.output, result.output

# Loading interactive command dispatch must also leave remote SDKs deferred.
import fast_agent.ui.live.command_io
import fast_agent.ui.live.controller

unused = {
    'a2a', 'requests', 'google.protobuf.json_format', 'prompt_toolkit',
    'opentelemetry.exporter.otlp.proto.http.trace_exporter',
}
loaded = unused.intersection(sys.modules)
assert not loaded, loaded
""",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_startup_composer_does_not_require_runtime_clients(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import fast_agent.ui.live.startup_workbench
import fast_agent.ui.live.startup_model_picker
import fast_agent.ui.live.workbench_app

loaded = {
    "openai", "anthropic", "mcp", "fast_agent.commands.payload_routes", "prompt_toolkit"
} & sys.modules.keys()
assert not loaded, loaded
""",
        ],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
