"""Exercise standalone command sheets against real CLI processes and files."""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

import pytest
import yaml

from tests.integration.cli.terminal import cli as _cli  # noqa: F401

if TYPE_CHECKING:
    from tests.integration.cli.terminal import _Cli

pytestmark = pytest.mark.integration
PROMPT = b"\x1b]133;B\x07"


@pytest.mark.parametrize(("args", "code"), [(("go",), 1), (("go", "--local"), 2)])
def test_explicit_picker_requires_an_interactive_terminal(
    cli: _Cli, args: tuple[str, ...], code: int
) -> None:
    with cli.terminal(*args, "--model", terminal="dumb", pick_model=True) as tty:
        tty.finish(code)
        tty.assert_primary_screen()
        assert "picker requires a terminal" in tty.visible()
        assert b"\x1b[?25l" not in tty.output


def test_model_search_hands_off_to_scrollback_and_resumes_the_session(cli: _Cli) -> None:
    home = cli.cwd / ".fast-agent"
    with cli.terminal(
        "go", "--live-mode", "scrollback", "--model", pick_model=True, session_home=home
    ) as tty:
        tty.expect(b"Ready")
        tty.send(b"qwen")
        tty.expect(b"qwen")
        start = len(tty.output)
        tty.send(b"\x1b")  # Clear rather than closing.
        tty.expect(b"passthrough", start=start)
        tty.send(b"\x07passthrough\r")  # Ctrl+G selects an exact model.
        tty.expect(PROMPT)
        tty.send(b"***FIXED_RESPONSE session-still-here\r")
        tty.expect(b"\x1b]7501;state=working")
        tty.expect(b"\x1b]7501;state=idle", start=tty.output.index(b"\x1b]7501;state=working"))
        tty.send(b"/exit\r")
        tty.finish()
        tty.assert_primary_screen()

    with cli.terminal(
        "go",
        "--live-mode",
        "scrollback",
        "--results",
        "history.json",
        "--model",
        pick_model=True,
        session_home=home,
    ) as tty:
        tty.expect(b"Resume previous")
        tty.send(b"\x0f")  # Ctrl+O lists sessions before chat starts.
        tty.expect(b"Resume session")
        tty.send(b"qwen-unmatched")
        tty.expect(b"No matching sessions")
        tty.send(b"\x15passthrough")  # Ctrl+U clears the session filter.
        tty.expect(b"1/1 sessions")
        start = len(tty.output)
        tty.send(b"\x1b")
        tty.expect(b"All sessions", start=start)
        tty.send(b"\x1b")
        tty.expect(b"Resume previous", start=start)
        tty.send(b"\x12")  # Ctrl+R resumes the displayed session.
        tty.expect(PROMPT)
        tty.send(b"/exit\r")
        tty.finish()
        tty.assert_primary_screen()

    messages = json.loads((cli.cwd / "history.json").read_bytes())["messages"]
    assert [m["content"][0]["text"] for m in messages] == [
        "***FIXED_RESPONSE session-still-here",
        "session-still-here",
    ]


@pytest.mark.parametrize("location", ["project", "explicit", "symlink"])
def test_startup_save_reopens_in_live_my_models(cli: _Cli, location: str) -> None:
    project = cli.cwd / "fast-agent.yaml"
    home = cli.cwd / (".selected" if location == "explicit" else ".special")
    if location == "symlink":
        home.mkdir()
        (cli.cwd / ".fast-agent").symlink_to(home, target_is_directory=True)
        (home / "fast-agent.yaml").write_text("session_history: false\n", encoding="utf-8")
    else:
        project.write_text("home: .special\nsession_history: false\n", encoding="utf-8")
    args = ["go", "--live-mode", "scrollback", "--no-shell", "--no-subagents"]
    if location == "explicit":
        args.extend(["--home", home.name, "--config-path", project.name])
    with cli.command(*args, "--model") as tty:
        tty.expect(b"Ready")
        tty.send(b"\x07generic.local-demo\x13")
        tty.expect(b"Save as")
        tty.send(b"\x15startup-local\r")
        tty.expect(b"Saved startup-local")
        tty.send(b"\x07passthrough\r")
        tty.expect(PROMPT)
        start = len(tty.output)
        tty.send(b"\x18m")
        tty.expect(b"Ready", start=start)
        tty.send(b"\t")
        tty.expect(b"startup-local", start=start)
        start = len(tty.output)
        tty.send(b"\x03")
        tty.expect(b"? shortcuts", start=start)
        tty.send(b"/exit\r")
        tty.finish()
        tty.assert_primary_screen()
    assert list(cli.cwd.rglob("startup-local.yaml")) == [
        home / "model-overlays" / "startup-local.yaml"
    ]


def test_startup_and_live_model_shortcuts_respect_no_home(cli: _Cli) -> None:
    with cli.terminal("go", "--live-mode", "scrollback", "--model", pick_model=True) as tty:
        tty.expect(b"Ready")
        tty.send(b"\x07generic.local-demo\x13")
        tty.expect(b"disabled with --no-home")
        tty.send(b"\x15passthrough\r")
        tty.expect(PROMPT)
        for open_picker in (b"/model switch\r", b"\x18m", b"\x18i"):
            start = len(tty.output)
            tty.send(open_picker)
            tty.expect(b"Ready", start=start)
            tty.send(b"\x07generic.local-demo\x13")
            tty.expect(b"disabled with --no-home", start=start)
            start = len(tty.output)
            tty.send(b"\x03")
            tty.expect(b"? shortcuts", start=start)
        tty.send(b"/exit\r")
        tty.finish()
        tty.assert_primary_screen()
    assert not (cli.cwd / ".fast-agent").exists()


def test_no_home_references_require_an_explicit_project_target_to_write(cli: _Cli) -> None:
    command = b"/model references set $system.fast generic.local-demo"
    result = cli.pipe(
        "go",
        input_data=b"\n".join(
            [command, command + b" --dry-run", command + b" --target project", b"/exit\n"]
        ),
    )
    assert result.returncode == 0, result.stderr
    output = result.stdout + result.stderr
    assert b"disabled with --no-home" in output
    assert b"Dry run only" in output
    assert not (cli.cwd / ".fast-agent").exists()
    assert yaml.safe_load((cli.cwd / "fast-agent.yaml").read_bytes()) == {
        "model_references": {"system": {"fast": "generic.local-demo"}}
    }


@pytest.mark.parametrize("dry_run", [False, True])
def test_setup_assigns_exact_model_to_named_reference(cli: _Cli, dry_run: bool) -> None:
    config = cli.cwd / "fast-agent.yaml"
    original = "session_history: false\n"
    config.write_text(original, encoding="utf-8")
    args = ["model", "setup", "$system.fast", "--target", "project"]
    if dry_run:
        args.append("--dry-run")
    with cli.command(*args, cols=42, rows=16) as tty:
        tty.expect(b"$system.fast")
        tty.send(b"\x07generic.local-demo")
        if dry_run:
            tty.send(b"\x13")
            tty.expect(b"saving is disabled")
        tty.send(b"\r")
        tty.finish()
        tty.assert_primary_screen()
        assert "generic.local-demo" in tty.visible()

    saved = config.read_text(encoding="utf-8")
    if dry_run:
        assert saved == original
    else:
        assert yaml.safe_load(saved) == {
            "session_history": False,
            "model_references": {"system": {"fast": "generic.local-demo"}},
        }


@pytest.mark.parametrize("explicit_home", [False, True])
def test_setup_tunes_a_repair_using_the_selected_config(cli: _Cli, explicit_home: bool) -> None:
    config = cli.cwd / "fast-agent.yaml"
    options = ["--target", "project"]
    if explicit_home:
        config.write_text("compaction: {auto: false}\n", encoding="utf-8")
        config = cli.cwd / ".custom" / "fast-agent.yaml"
        config.parent.mkdir()
        options = ["--home", ".custom"]
    config.write_text(
        'default_model: "$system.default"\n'
        'model_references: {system: {default: ""}}\n'
        "compaction: {threshold: 0.6}\n",
        encoding="utf-8",
    )
    with cli.command("model", "setup", "$system.default", *options) as tty:
        tty.expect(b"Ready")
        tty.send(b"\x07generic.local-demo\x183")  # Exact entry, then Ctrl+x 3 to tune.
        tty.expect(b"tune model")
        tty.send(b"128k")
        tty.expect(b"76,800 tokens (Auto)")
        tty.send(b"\r\r")  # Apply the tuning and assign the reference.
        tty.finish()
        tty.assert_primary_screen()
    saved = yaml.safe_load(config.read_bytes())
    assert (
        saved["model_references"]["system"]["default"] == "generic.local-demo?context_window=128k"
    )


@pytest.mark.parametrize(
    ("target", "explicit_home"),
    [("project", False), ("env", False), ("env", True)],
)
def test_setup_saved_model_resolves_in_the_selected_home(
    cli: _Cli, target: str, explicit_home: bool
) -> None:
    project = cli.cwd / "fast-agent.yaml"
    project.write_text("home: .special\nsession_history: false\n", encoding="utf-8")
    home = cli.cwd / (".selected" if explicit_home else ".special")
    args = ["model", "setup", "$system.fast", "--target", target]
    if explicit_home:
        args.extend(["--home", home.name])
    with cli.command(*args) as tty:
        tty.expect(b"$system.fast")
        tty.send(b"\x07generic.local-test\x13")
        tty.expect(b"Save as")
        tty.send(b"\x15sheet-local\r")
        tty.expect(b"Saved sheet-local")
        tty.send(b"\r")
        tty.finish()
        tty.assert_primary_screen()
        needs_home_flag = target == "env" and not explicit_home
        assert ("fast-agent --home .special go" in tty.visible()) == needs_home_flag

    assert (home / "model-overlays" / "sheet-local.yaml").is_file()
    assert not (cli.cwd / ".fast-agent" / "model-overlays" / "sheet-local.yaml").exists()
    if target == "env":
        assert "model_references" not in yaml.safe_load(project.read_bytes())
        cli.env["FAST_AGENT_HOME"] = str(home)
    # Verify real resolution without the original picker's in-memory snapshot.
    resolve = """
from fast_agent.config import get_settings
from fast_agent.core.model_resolution import resolve_model_reference
from fast_agent.llm.model_factory import ModelFactory

spec = resolve_model_reference("$system.fast", get_settings().model_references)
assert spec == "sheet-local"
assert ModelFactory.resolve_model_spec(spec).wire_model_name == "local-test"
"""
    with cli.program(sys.executable, "-c", resolve, interactive=False) as tty:
        tty.finish()


@pytest.mark.parametrize(
    ("model", "options", "label", "provider"),
    [
        ("gpt-5.4-mini", (), "Responses", "responses"),
        ("google/gemma-4-31b-it", (), "HuggingFace", "hf"),
        ("qwen/qwen3.6-27b", (), "Groq", "groq"),
        ("openai/gpt-oss-20b", (), "HuggingFace", "hf"),
        ("google/gemma-4-31b-it", ("--provider", "openrouter"), "OpenRouter", "openrouter"),
    ],
)
def test_catalog_export_previews_metadata_without_credentials(
    cli: _Cli, model: str, options: tuple[str, ...], label: str, provider: str
) -> None:
    with cli.command("model", "export", "--dry-run", *options) as tty:
        tty.expect(b"Export a model")
        start = len(tty.output)
        tty.send(model.encode())
        tty.expect(model.encode(), start=start)
        tty.expect(label.encode(), start=tty.output.index(model.encode(), start))
        tty.send(b"\r")
        tty.finish()
        tty.assert_primary_screen()
        _, marker, manifest = tty.visible().partition("# Dry-run: would write overlay")
        assert marker, tty.tail()
        saved = yaml.safe_load(manifest.split("\n", 1)[1])
        assert saved["model"] == model
        assert saved["provider"] == provider
    assert not list(cli.cwd.rglob("*.yaml"))


@pytest.mark.parametrize(
    ("name", "keys", "section", "field", "expected"),
    [
        ("shell", b"\x1535", "shell_execution", "timeout_seconds", 35),
        ("display", b"\t\t\x1b[C", "logger", "streaming", "plain"),
    ],
)
def test_config_save_and_cancel(
    cli: _Cli, name: str, keys: bytes, section: str, field: str, expected: str | int
) -> None:
    config = cli.cwd / "fast-agent.yaml"
    config.write_text("session_history: false\n", encoding="utf-8")
    for save in (False, True):
        before = config.read_bytes()
        with cli.command("config", name, "--config", config.name) as tty:
            tty.expect(f"{name.title()} Settings".encode())
            tty.send(keys)
            tty.expect(str(expected).encode())
            tty.send(b"\r" if save else b"\x1b")
            tty.finish()
            tty.assert_primary_screen()
        if not save:
            assert config.read_bytes() == before
    data = yaml.safe_load(config.read_bytes())
    assert not data["session_history"]
    assert data[section][field] == expected


@pytest.mark.parametrize("name", ["shell", "display"])
def test_config_without_a_keyboard_leaves_the_file_untouched(cli: _Cli, name: str) -> None:
    config = cli.cwd / "fast-agent.yaml"
    args = ("config", name, "--config", config.name)
    with cli.program(
        sys.executable, "-m", "fast_agent.cli", "--no-update-check", *args, interactive=False
    ) as tty:
        tty.finish()
        tty.assert_primary_screen()
        assert "Configuration cancelled" in tty.visible()
    assert not config.exists()


def test_shell_editor_distinguishes_blank_and_automatic_output_limits(cli: _Cli) -> None:
    config = cli.cwd / "fast-agent.yaml"
    config.write_text(
        "shell_execution:\n"
        "  timeout_seconds: 123\n"
        "  output_byte_limit: 32000\n"
        "  running_output_byte_limit: 7001\n",
        encoding="utf-8",
    )
    args = ("config", "shell", "--config", config.name)
    with cli.command(*args) as tty:
        tty.expect(b"Running Output Byte Limit")
        tty.send(b"\x15" + b"\t" * 4 + b"\x15\t\x15255\r")
        tty.expect("Must be ≥ 256".encode())
        tty.send(b"\x15\x13")
        tty.finish()
        tty.assert_primary_screen()
    shell = yaml.safe_load(config.read_bytes())["shell_execution"]
    assert "timeout_seconds" not in shell
    assert "output_byte_limit" not in shell
    assert shell["running_output_byte_limit"] is None

    # Reopen and request automatic sizing, then set the smallest running limit.
    for keys, running_limit in ((b"\t" * 4 + b"0", None), (b"\t" * 5 + b"256", 256)):
        with cli.command(*args) as tty:
            tty.expect(b"Running Output Byte Limit")
            tty.send(keys + b"\r")
            tty.finish()
            tty.assert_primary_screen()
        shell = yaml.safe_load(config.read_bytes())["shell_execution"]
        assert shell["output_byte_limit"] is None
        assert shell["running_output_byte_limit"] == running_limit
