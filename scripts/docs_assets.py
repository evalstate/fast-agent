#!/usr/bin/env python3
"""Build and record committed documentation assets.

Usage:
    uv run scripts/docs_assets.py list
    uv run scripts/docs_assets.py check
    uv run scripts/docs_assets.py build
    uv run scripts/docs_assets.py record tui-shell
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs" / "docs"
ASSETS = ROOT / "docs" / "docs" / "assets"
VENDOR_ASCIINEMA = ASSETS / "vendor" / "asciinema-player"
ASCIINEMA_INDEX = ASSETS / "asciinema-index.json"


@dataclass(frozen=True)
class TerminalCastScenario:
    name: str
    title: str
    output: Path
    cols: int
    rows: int
    idle_time_limit: float
    prompt: str
    shell_command: str
    notes: str = ""


@dataclass(frozen=True)
class CastRecorder:
    name: str
    command: str
    notes: str = ""


def _tui_shell_scenario() -> TerminalCastScenario:
    return TerminalCastScenario(
        name="tui-shell",
        title="Review local changes in fast-agent Live",
        output=ASSETS / "tui" / "tui-shell.cast",
        cols=88,
        rows=27,
        idle_time_limit=1.5,
        prompt="",
        shell_command=(
            'uv run --no-sync --project "$ROOT" fast-agent --no-update-check'
            " go --model passthrough --shell"
        ),
        notes="Offline shell walkthrough with a temporary Git repository and no model requests.",
    )


def _navigation_scenario(name: str, title: str, rows: int) -> TerminalCastScenario:
    return TerminalCastScenario(
        name=name,
        title=title,
        output=ASSETS / "tui" / f"{name}.cast",
        cols=100 if name == "tui-tools" else 88,
        rows=rows,
        idle_time_limit=2,
        prompt="",
        shell_command=(
            "fast-agent --no-update-check go --model docs-demo --no-shell --no-subagents"
            + (" --ptc-search" if name != "tui-history" else "")
        ),
        notes="Live with a scripted local model and a tmux caption showing each shortcut.",
    )


def _model_picker_scenario() -> TerminalCastScenario:
    command = os.environ.get(
        "FAST_AGENT_MODEL_PICKER_DEMO_COMMAND", "fast-agent --no-update-check go --model"
    )
    return TerminalCastScenario(
        name="model-picker",
        title="fast-agent model picker",
        output=ASSETS / "models" / "model-picker.cast",
        cols=int(os.environ.get("FAST_AGENT_MODEL_PICKER_DEMO_COLS", "104")),
        rows=int(os.environ.get("FAST_AGENT_MODEL_PICKER_DEMO_ROWS", "22")),
        idle_time_limit=float(
            os.environ.get("FAST_AGENT_MODEL_PICKER_DEMO_IDLE_TIME_LIMIT", "1.3")
        ),
        prompt="",
        shell_command=command,
        notes="Fullscreen picker with placeholder environment keys; no inference requests.",
    )


def _llamacpp_quickstart_scenario() -> TerminalCastScenario:
    return TerminalCastScenario(
        name="llamacpp-quickstart",
        title="Start a chat with fast-agent local",
        output=ASSETS / "models" / "llamacpp-quickstart.cast",
        cols=90,
        rows=18,
        idle_time_limit=3,
        prompt="Name the capital of Italy. One word.",
        shell_command="bash --noprofile --rcfile .demo-shell -i",
        notes="Live inference. Warms up the active model on a locally discoverable llama.cpp server.",
    )


def _llamacpp_scenario() -> TerminalCastScenario:
    return TerminalCastScenario(
        name="llamacpp-local",
        title="Connect to llama.cpp in the fast-agent model picker",
        output=ASSETS / "models" / "llamacpp-local.cast",
        cols=100,
        rows=20,
        idle_time_limit=3,
        prompt="Translate to Italian (answer only): Good morning",
        shell_command="fast-agent --no-update-check go --model",
        notes=(
            "Live inference. Requires a single llama.cpp model on localhost:19931 "
            "(SSH forwarding works). Warms the model before capture."
        ),
    )


def _skills_direct_install_scenario() -> TerminalCastScenario:
    return TerminalCastScenario(
        name="skills-direct-install",
        title="fast-agent direct skill install",
        output=ASSETS / "tui" / "skills-direct-install.cast",
        cols=int(os.environ.get("FAST_AGENT_SKILLS_DEMO_COLS", "96")),
        rows=int(os.environ.get("FAST_AGENT_SKILLS_DEMO_ROWS", "24")),
        idle_time_limit=float(os.environ.get("FAST_AGENT_SKILLS_DEMO_IDLE_TIME_LIMIT", "1.3")),
        prompt="",
        shell_command="bash --noprofile --rcfile .demo-shell -i",
    )


def _skills_slash_commands_scenario() -> TerminalCastScenario:
    command = os.environ.get(
        "FAST_AGENT_SKILLS_SLASH_DEMO_COMMAND",
        "fast-agent --no-update-check go -x --model passthrough",
    )
    return TerminalCastScenario(
        name="skills-slash-commands",
        title="fast-agent skills slash commands",
        output=ASSETS / "tui" / "skills-slash-commands.cast",
        cols=int(os.environ.get("FAST_AGENT_SKILLS_SLASH_DEMO_COLS", "96")),
        rows=int(os.environ.get("FAST_AGENT_SKILLS_SLASH_DEMO_ROWS", "29")),
        idle_time_limit=float(
            os.environ.get("FAST_AGENT_SKILLS_SLASH_DEMO_IDLE_TIME_LIMIT", "1.3")
        ),
        prompt="",
        shell_command=command,
    )


def _skills_over_mcp_scenario() -> TerminalCastScenario:
    command = os.environ.get(
        "FAST_AGENT_SKILLS_MCP_DEMO_COMMAND",
        "fast-agent --no-update-check go --no-shell --model passthrough",
    )
    return TerminalCastScenario(
        name="skills-over-mcp",
        title="fast-agent Skills over MCP",
        output=ASSETS / "tui" / "skills-over-mcp.cast",
        cols=int(os.environ.get("FAST_AGENT_SKILLS_MCP_DEMO_COLS", "96")),
        rows=int(os.environ.get("FAST_AGENT_SKILLS_MCP_DEMO_ROWS", "26")),
        idle_time_limit=float(os.environ.get("FAST_AGENT_SKILLS_MCP_DEMO_IDLE_TIME_LIMIT", "1.3")),
        prompt="",
        shell_command=command,
        notes=(
            "Default fullscreen Live, with a loopback SEP-2640 Skills fixture; "
            "searches an MCP registry and verifies its resource manifest on install."
        ),
    )


def _mcp_tool_schema_scenario() -> TerminalCastScenario:
    return TerminalCastScenario(
        name="mcp-tool-schema",
        title="Inspect MCP tools and their schemas in Live",
        output=ASSETS / "tui" / "mcp-tool-schema.cast",
        cols=88,
        rows=28,
        idle_time_limit=3,
        prompt="",
        shell_command="fast-agent --no-update-check go --model passthrough --no-shell --no-subagents",
        notes="Lists two local MCP fixture tools and inspects the input and output of hf_whoami.",
    )


def _hf_image_generation_scenario() -> TerminalCastScenario:
    return TerminalCastScenario(
        name="hf-image-generation",
        title="fast-agent Live · MCP image and transport activity",
        output=ASSETS / "tui" / "hf-image-generation.cast",
        cols=106,
        rows=32,
        idle_time_limit=2.5,
        prompt="Generate an alpine lake at sunrise, with pine silhouettes and warm reflections.",
        shell_command="fast-agent --no-update-check go --name studio",
        notes=(
            "Local modern Streamable HTTP fixture and scripted model. "
            "Renders the earlier Z-Image Turbo sample and inspects JSON, SSE, and progress."
        ),
    )


def _elicitation_sandbox_scenario() -> TerminalCastScenario:
    return TerminalCastScenario(
        name="elicitation-sandbox",
        title="Modern request-scoped MCP elicitation",
        output=ASSETS / "mcp" / "elicitation-sandbox.cast",
        cols=int(os.environ.get("FAST_AGENT_ELICITATION_DEMO_COLS", "92")),
        rows=int(os.environ.get("FAST_AGENT_ELICITATION_DEMO_ROWS", "24")),
        idle_time_limit=float(os.environ.get("FAST_AGENT_ELICITATION_DEMO_IDLE_TIME_LIMIT", "1.3")),
        prompt="***CALL_TOOL start_t4_small_sandbox",
        shell_command="fast-agent --no-update-check go --model passthrough --servers sandbox",
        notes="Runs the local t4-small quickstart server in fullscreen Live with passthrough.",
    )


def _mcp_inspect_legacy_scenario() -> TerminalCastScenario:
    return TerminalCastScenario(
        name="mcp-inspect-legacy",
        title="fast-agent legacy remote MCP status",
        output=ASSETS / "mcp" / "mcp-inspect-legacy.cast",
        cols=int(os.environ.get("FAST_AGENT_MCP_LEGACY_DEMO_COLS", "120")),
        rows=int(os.environ.get("FAST_AGENT_MCP_LEGACY_DEMO_ROWS", "29")),
        idle_time_limit=float(os.environ.get("FAST_AGENT_MCP_LEGACY_DEMO_IDLE_TIME_LIMIT", "1.3")),
        prompt="",
        shell_command="fast-agent --no-update-check go --model passthrough",
        notes=(
            "Deterministic local legacy Streamable HTTP server; demonstrates "
            "MCP-Session-Id capture, health pings, and a high-resolution timeline."
        ),
    )


def _scenarios() -> dict[str, TerminalCastScenario]:
    scenarios = [
        _tui_shell_scenario(),
        _navigation_scenario("tui-history", "Find and edit an earlier prompt", 23),
        _navigation_scenario("tui-tools", "Select tool definitions for the next prompt", 24),
        _navigation_scenario("tui-transcript", "Inspect a tool search and its Python code", 27),
        _model_picker_scenario(),
        _llamacpp_quickstart_scenario(),
        _llamacpp_scenario(),
        _skills_direct_install_scenario(),
        _skills_slash_commands_scenario(),
        _skills_over_mcp_scenario(),
        _mcp_tool_schema_scenario(),
        _hf_image_generation_scenario(),
        _elicitation_sandbox_scenario(),
        _mcp_inspect_legacy_scenario(),
    ]
    return {scenario.name: scenario for scenario in scenarios}


def _a2a_recorders() -> dict[Path, CastRecorder]:
    a2a_assets = ASSETS / "a2a"
    return {
        (a2a_assets / "a2a-client-input-required.cast").relative_to(ROOT): CastRecorder(
            name="a2a-client-input-required",
            command="uv run scripts/a2a_docs_pipeline.py record",
            notes="Live session with a local A2A test server; inspect, answer and verify task completion.",
        ),
        (a2a_assets / "a2a-server-card.cast").relative_to(ROOT): CastRecorder(
            name="a2a-server-card",
            command="uv run scripts/a2a_docs_pipeline.py record",
            notes="Local A2A server card recorded with curl and jq.",
        ),
    }


def _cast_recorders() -> dict[Path, CastRecorder]:
    recorders = {
        scenario.output.relative_to(ROOT): CastRecorder(
            name=scenario.name,
            command=f"uv run scripts/docs.py cast-build {scenario.name}",
            notes=scenario.notes,
        )
        for scenario in _scenarios().values()
    }
    recorders[(ASSETS / "herdr" / "herdr-wake-loop.cast").relative_to(ROOT)] = CastRecorder(
        name="herdr-wake-loop",
        command=(
            "asciinema rec --cols 120 --rows 23 --idle-time-limit 2.8 "
            "-c 'hc attach lead' docs/docs/assets/herdr/herdr-wake-loop.cast"
        ),
        notes=(
            "Manual recording in an isolated hc session: a local model fixture launches two checks, "
            "opens the Live task inspector, and wakes on their reports. No provider cache is used."
        ),
    )
    recorders.update(_a2a_recorders())
    return recorders


_ATTR_RE = re.compile(r"""(?P<name>data-fa-[\w-]+|class)=["'](?P<value>[^"']*)["']""")
_DEMO_RE = re.compile(r"<div\b(?P<attrs>[^>]*\bdata-fa-asciinema-cast=[^>]*)>", re.DOTALL)


def _attrs(fragment: str) -> dict[str, str]:
    return {match.group("name"): match.group("value") for match in _ATTR_RE.finditer(fragment)}


def _resolve_docs_asset_reference(page: Path, value: str) -> Path:
    if "assets/" in value:
        return (DOCS / value[value.index("assets/") :]).relative_to(ROOT)
    resolved = (page.parent / value).resolve()
    try:
        return resolved.relative_to(ROOT)
    except ValueError:
        return resolved


def _embedded_casts() -> dict[Path, list[dict[str, object]]]:
    embeds: dict[Path, list[dict[str, object]]] = {}
    for page in sorted(DOCS.rglob("*.md")):
        text = page.read_text(encoding="utf-8")
        for match in _DEMO_RE.finditer(text):
            attrs = _attrs(match.group("attrs"))
            cast_ref = attrs.get("data-fa-asciinema-cast")
            if cast_ref is None:
                continue
            asset = _resolve_docs_asset_reference(page, cast_ref)
            embeds.setdefault(asset, []).append(
                {
                    "page": str(page.relative_to(ROOT)),
                    "reference": cast_ref,
                    "cols": _optional_int(attrs.get("data-fa-asciinema-cols")),
                    "rows": _optional_int(attrs.get("data-fa-asciinema-rows")),
                    "idle_time_limit": _optional_float(
                        attrs.get("data-fa-asciinema-idle-time-limit")
                    ),
                    "poster": attrs.get("data-fa-asciinema-poster"),
                    "autoplay": attrs.get("data-fa-asciinema-autoplay") == "true",
                    "fit": attrs.get("data-fa-asciinema-fit"),
                }
            )
    return embeds


def _optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_float(value: str | None) -> float | None:
    if value is None:
        return None
    return float(value)


def _cast_header(path: Path) -> dict[str, object]:
    try:
        first_line = path.read_text(encoding="utf-8").splitlines()[0]
    except IndexError:
        return {}
    data = json.loads(first_line)
    return data if isinstance(data, dict) else {}


def _cast_line_count(path: Path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def _relative(path: Path) -> str:
    if not path.is_absolute():
        return str(path)
    return str(path.relative_to(ROOT))


def _asciinema_index() -> dict[str, object]:
    embeds = _embedded_casts()
    recorders = _cast_recorders()
    cast_paths = sorted(
        {path.relative_to(ROOT) for path in ASSETS.rglob("*.cast")} | set(embeds) | set(recorders)
    )
    casts: list[dict[str, object]] = []
    for path in cast_paths:
        abs_path = ROOT / path if not path.is_absolute() else path
        header = _cast_header(abs_path) if abs_path.exists() else {}
        recorder = recorders.get(path)
        embedded = embeds.get(path, [])
        problems: list[str] = []
        if not abs_path.exists():
            problems.append("missing asset")
        if recorder is None:
            problems.append("missing recorder")
        for embed in embedded:
            cols = embed.get("cols")
            rows = embed.get("rows")
            idle_time_limit = embed.get("idle_time_limit")
            if header and cols is not None and header.get("width") != cols:
                problems.append(f"{embed['page']} cols {cols} != cast width {header.get('width')}")
            if header and rows is not None and header.get("height") != rows:
                problems.append(
                    f"{embed['page']} rows {rows} != cast height {header.get('height')}"
                )
            if header and idle_time_limit is not None:
                header_idle = header.get("idle_time_limit")
                if header_idle is not None and float(header_idle) != float(idle_time_limit):
                    problems.append(
                        f"{embed['page']} idle {idle_time_limit} != cast idle {header_idle}"
                    )
        casts.append(
            {
                "path": _relative(path),
                "present": abs_path.exists(),
                "title": header.get("title"),
                "width": header.get("width"),
                "height": header.get("height"),
                "idle_time_limit": header.get("idle_time_limit"),
                "timestamp": header.get("timestamp"),
                "line_count": _cast_line_count(abs_path) if abs_path.exists() else 0,
                "recorder": recorder.name if recorder else None,
                "record_command": recorder.command if recorder else None,
                "notes": recorder.notes if recorder else "",
                "embedded": embedded,
                "problems": problems,
            }
        )
    return {
        "schema": 1,
        "description": "Internal review index for committed asciinema docs recordings.",
        "casts": casts,
    }


def _write_asciinema_index() -> None:
    ASCIINEMA_INDEX.write_text(
        json.dumps(_asciinema_index(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_asciinema_index() -> None:
    _write_asciinema_index()


def _asciinema_index_problems() -> list[str]:
    index = _asciinema_index()
    problems: list[str] = []
    for cast in index["casts"]:
        cast_problems = cast.get("problems", [])
        if isinstance(cast_problems, list):
            problems.extend(f"{cast['path']}: {problem}" for problem in cast_problems)
    expected = json.dumps(index, indent=2, sort_keys=True) + "\n"
    if not ASCIINEMA_INDEX.exists():
        problems.append(f"{ASCIINEMA_INDEX.relative_to(ROOT)} is missing")
    elif ASCIINEMA_INDEX.read_text(encoding="utf-8") != expected:
        problems.append(
            f"{ASCIINEMA_INDEX.relative_to(ROOT)} is stale; run `uv run scripts/docs.py assets`"
        )
    return problems


def asciinema_index_problems() -> list[str]:
    return _asciinema_index_problems()


# Captions occupy a tmux status line outside the application screen.
_KEY_STRIP = """
caption() {
  m set-option -t "$SESSION" 'status-format[0]' \\
    "#[bg=colour80,fg=colour16,bold]  $1  #[bg=colour24,fg=colour231,nobold]  $2"
}

m set-option -t "$SESSION" status-position top
m set-option -t "$SESSION" status-style 'bg=colour24,fg=colour231'
m set-option -t "$SESSION" status on

press() {
  caption "$1" "$2"
  sleep 0.25
  m send-keys -t "$SESSION" "$3"
  sleep 1
}
"""


def _model_picker_record_script(scenario: TerminalCastScenario) -> str:
    navigation_wait = os.environ.get("FAST_AGENT_MODEL_PICKER_DEMO_NAVIGATION_WAIT", "1.15")
    final_wait = os.environ.get("FAST_AGENT_MODEL_PICKER_DEMO_FINAL_WAIT", "1.3")
    command = scenario.shell_command.replace("'", "'\"'\"'")
    return f"""#!/usr/bin/env bash
set -euo pipefail

DEMO="$(mktemp -d)"
mkdir "$DEMO/home" "$DEMO/workspace"

# Use an isolated PTY and inert keys to show the picker's "ready" state.
m() {{
  env -i HOME="$DEMO/home" PATH="$PATH" LANG=C.UTF-8 SHELL=/bin/bash \\
    TERM=xterm-256color COLORTERM=truecolor FAST_AGENT_KEYRING_NOTICE=0 \\
    OPENAI_API_KEY=fixture-openai ANTHROPIC_API_KEY=fixture-anthropic HF_TOKEN=fixture-huggingface \\
    tmux -S "$DEMO/tmux.sock" -f /dev/null "$@"
}}

cleanup() {{
  m kill-server 2>/dev/null || true
  rm -rf "$DEMO"
}}
trap cleanup EXIT

m new-session -d -s demo -c "$DEMO/workspace" -x {scenario.cols} -y {scenario.rows} '{command}'
SESSION=demo
{_KEY_STRIP}
caption 'Model picker' 'Save a custom model without starting a chat'

for ((attempt = 0; attempt < 60; attempt++)); do
  if [[ "$(m capture-pane -pt demo)" == *"Choose a model to start."* ]]; then
    break
  fi
  sleep 0.1
done

if ((attempt == 60)); then
  echo "The model picker did not open." >&2
  exit 1
fi

(
  sleep {navigation_wait}
  caption 'sol' 'Filter ready models'
  m send-keys -lt demo sol
  sleep {navigation_wait}
  caption 'F3' 'Tune the selected model'
  m send-keys -t demo F3
  sleep {navigation_wait}
  caption '→ →' 'Raise reasoning effort to xhigh'
  m send-keys -t demo Right Right
  sleep {navigation_wait}
  caption '↓  128k' 'Set the context window'
  m send-keys -t demo Down
  m send-keys -lt demo 128k
  sleep {navigation_wait}
  caption '↓  70' 'Compact at 70% of the window'
  m send-keys -t demo Down
  m send-keys -lt demo 70
  sleep {navigation_wait}
  caption 'Ctrl+S' 'Save a copy with these defaults'
  m send-keys -t demo C-s
  sleep {navigation_wait}
  caption 'Ctrl+U' 'Clear the suggested name and type sol-focus'
  m send-keys -t demo C-u
  m send-keys -lt demo sol-focus
  sleep {navigation_wait}
  caption 'Enter' 'Save sol-focus in My Models'
  m send-keys -t demo Enter
  sleep {final_wait}
  m detach-client -s demo
) &

m attach-session -t demo
"""


def _missing_tools(tools: tuple[str, ...]) -> list[str]:
    return [tool for tool in tools if shutil.which(tool) is None]


def require_recording_tools(tools: tuple[str, ...] = ("asciinema", "tmux")) -> None:
    missing = _missing_tools(tools)
    if missing:
        raise RuntimeError("Cannot record docs assets; missing tools: " + ", ".join(missing))


def _terminal_demo_record_script(
    scenario: TerminalCastScenario,
    *,
    workspace: str = "skills-demo",
    setup: str = "",
    prepare: str = "",
    steps: str,
) -> str:
    """Record in an isolated workspace and tmux server without user config or credentials."""
    session = f"fast_agent_docs_{scenario.name.replace('-', '_')}"
    command = scenario.shell_command.replace("'", "'\"'\"'")
    return f"""#!/usr/bin/env bash
set -euo pipefail

SESSION='{session}'
ROOT='{ROOT}'
demo=$(mktemp -d)
mkdir -p "$demo/home" "$demo/tmux" "$demo/docs/{workspace}/.fast-agent"
touch "$demo/home/.hushlogin"
cd "$demo/docs/{workspace}"
printf '{{}}\\n' > .fast-agent/fast-agent.yaml
server_pid=

demo_env() {{
  env -i HOME="$demo/home" PATH="$PATH" LANG=C.UTF-8 LC_ALL=C.UTF-8 \\
    TERM=xterm-256color COLORTERM=truecolor SHELL=/bin/bash \\
    FAST_AGENT_KEYRING_NOTICE=0 TMUX_TMPDIR="$demo/tmux" "$@"
}}

m() {{
  demo_env tmux -f /dev/null "$@"
}}

clean_up() {{
  m kill-server 2>/dev/null || true
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
  rm -rf "$demo"
}}
trap clean_up EXIT

type_line() {{
  local text="$1" i
  for (( i=0; i<${{#text}}; i++ )); do
    m send-keys -l -t "$SESSION" "${{text:i:1}}"
    sleep 0.025
  done
}}

submit() {{
  type_line "$1"
  sleep 0.20
  m send-keys -t "$SESSION" Enter
}}

wait_for() {{
  local text="$1" until=$((SECONDS + 20))
  while (( SECONDS < until )); do
    if m capture-pane -p -t "$SESSION" | grep -F -- "$text" >/dev/null; then
      return 0
    fi
    sleep 0.1
  done
  printf 'Waiting for %s\\n' "$text" >&2
  m capture-pane -p -t "$SESSION" >&2 || true
  return 1
}}

{setup}

m new-session -d -s "$SESSION" -x {scenario.cols} -y {scenario.rows} \\
  '{command}' \\; set-option status off
{prepare}
(
  trap 'm kill-session -t "$SESSION" 2>/dev/null || true' EXIT
  {steps}
  sleep 1.5
) &
driver_pid=$!
m attach-session -t "$SESSION" || true
wait "$driver_pid"
"""


def _skills_demo_git_setup() -> str:
    return """mkdir -p catalog/field-notes
cat > catalog/field-notes/SKILL.md <<'SKILL'
---
name: field-notes
description: Turn field observations into a concise, timestamped report.
---

# Field notes

Group observations by location and preserve their timestamps.
SKILL
demo_env git -C catalog init -q
demo_env git -C catalog config user.email docs@example.com
demo_env git -C catalog config user.name 'Docs Demo'
demo_env git -C catalog add .
demo_env git -C catalog commit -qm 'Add field notes skill'

cat > publish-revision <<'SH'
#!/usr/bin/env bash
set -e
printf '\\n## Checklist\\n\\nFlag any uncertain identifications.\\n' >> catalog/field-notes/SKILL.md
git -C catalog commit -qam 'Add a checklist to field notes'
printf 'Published field-notes revision 2.\\n'
SH
chmod +x publish-revision
"""


def _llamacpp_quickstart_record_script(scenario: TerminalCastScenario) -> str:
    return _terminal_demo_record_script(
        scenario,
        workspace="llama.cpp",
        setup=r"""printf '%s\n' "PS1='\$ '" "export CI=1" > .demo-shell
demo_env fast-agent --no-update-check local --home "$demo/warmup" \
  -m "Name the capital of France. One word." >"$demo/warmup.log" 2>&1 || {
    cat "$demo/warmup.log" >&2
    exit 1
  }
""",
        prepare="""wait_for '$'
"""
        + _KEY_STRIP
        + """
caption 'fast-agent local' 'Connect to the active llama.cpp model'
""",
        steps=f"""sleep 0.4
  type_line 'fast-agent local'
  sleep 0.6
  m send-keys -t "$SESSION" Enter
  wait_for 'F3 view'
  sleep 0.6
  type_line {shlex.quote(scenario.prompt)}
  sleep 0.4
  m send-keys -t "$SESSION" Enter
  wait_for ' out · ctx'
""",
    )


def _llamacpp_record_script(scenario: TerminalCastScenario) -> str:
    # A nonstandard loopback port exercises URL entry without publishing a real server address.
    return _terminal_demo_record_script(
        scenario,
        workspace="llama.cpp",
        setup="""endpoint=http://localhost:19931
demo_env fast-agent --no-update-check local --home "$demo/warmup" --base-url "$endpoint" \\
  -m "Translate to Italian (answer only): Thank you" >"$demo/warmup.log" 2>&1 || {
    echo "Could not warm up llama.cpp at $endpoint" >&2
    cat "$demo/warmup.log" >&2
    exit 1
  }
""",
        prepare="""wait_for 'Choose a model to start.'
"""
        + _KEY_STRIP
        + """
caption 'fast-agent go --model' 'Choose a server in the fullscreen picker'
""",
        steps=f"""sleep 1.1
  press 'Tab' 'Open My Models' Tab
  press '+' 'Connect to another address' +
  wait_for 'Endpoint URL'
  caption 'URL' 'Type or paste the server address (here, an SSH tunnel)'
  type_line "$endpoint"
  sleep 1.3
  press 'Enter' 'Discover models on this server' Enter
  wait_for 'Discovered models'
  sleep 1
  press 'Enter' 'Use this model for the current session' Enter
  wait_for 'F3 view'
  caption 'Prompt' 'Send a short translation request'
  type_line {shlex.quote(scenario.prompt)}
  sleep 0.4
  caption 'Enter' 'Run on the loaded model'
  m send-keys -t "$SESSION" Enter
  wait_for ' out · ctx'
  caption 'Reply' 'The answer came from llama.cpp'
  sleep 1
""",
    )


def _skills_direct_install_record_script(scenario: TerminalCastScenario) -> str:
    return _terminal_demo_record_script(
        scenario,
        setup=_skills_demo_git_setup()
        + r"""printf '%s\n' "PS1='\$ '" > .demo-shell
""",
        steps="""wait_for '$'
  sleep 0.4
  submit 'fast-agent skills add ./catalog/field-notes'
  wait_for 'Skill Installed'
  sleep 0.9
  submit 'fast-agent skills update --check'
  wait_for 'up to date'
  sleep 1.1
  submit './publish-revision'
  wait_for 'Published field-notes revision 2.'
  sleep 0.8
  submit 'fast-agent skills update'
  wait_for 'updated'
""",
    )


def _skills_slash_commands_record_script(scenario: TerminalCastScenario) -> str:
    return _terminal_demo_record_script(
        scenario,
        setup=_skills_demo_git_setup(),
        steps="""wait_for 'passthrough'
  sleep 0.8
  type_line '/ski'
  sleep 0.8
  submit 'lls add ./catalog/field-notes'
  wait_for 'Installed skill: field-notes'
  sleep 1.1
  submit '! ./publish-revision'
  wait_for 'Published field-notes revision 2.'
  sleep 0.8
  submit '/skills update --check'
  wait_for 'update available'
  sleep 1.1
  submit '/skills update'
  wait_for 'updated'
""",
    )


def _skills_over_mcp_record_script(scenario: TerminalCastScenario) -> str:
    server_url = os.environ.get("FAST_AGENT_SKILLS_MCP_DEMO_SERVER")
    setup = ""
    if server_url is None:
        server_url = "http://127.0.0.1:8769/mcp"
        setup = """env -i HOME="$demo/home" PATH="$PATH" LANG=C.UTF-8 \\
  python "$ROOT/scripts/docs_mcp_skills_server.py" --port 8769 --ready-file "$demo/ready" \\
    >"$demo/server.log" 2>&1 &
server_pid=$!
while [[ ! -f "$demo/ready" ]]; do
  kill -0 "$server_pid" 2>/dev/null || { cat "$demo/server.log" >&2; exit 1; }
  sleep 0.05
done
"""
    server_url = server_url.replace("'", "'\"'\"'")
    return _terminal_demo_record_script(
        scenario,
        setup=setup,
        steps=f"""wait_for 'passthrough'
  sleep 0.8
  submit '/mcp connect --name field-guide {server_url}'
  wait_for 'field-guide connected'
  sleep 1.0
  submit '/mcp'
  wait_for 'mcp servers'
  sleep 0.4
  m send-keys -t "$SESSION" Enter
  wait_for '3 live'
  sleep 1.6
  m send-keys -t "$SESSION" s
  wait_for 'trail-brief'
  sleep 1.4
  m send-keys -t "$SESSION" Escape
  wait_for 'passthrough'
  submit '/skills registry field-guide'
  wait_for 'Registry set to:'
  sleep 0.8
  submit '/skills search field observations'
  wait_for 'filter: field observations'
  wait_for 'install local copy (advanced)'
  sleep 1.6
  m send-keys -t "$SESSION" Enter
  wait_for 'SHA-256 verified (unverified publisher)'
""",
    )


_MCP_DEMO_SERVER = """env -i HOME="$demo/home" PATH="$PATH" LANG=C.UTF-8 \\
  python "$ROOT/scripts/docs_mcp_image_server.py" --port-file "$demo/port" \\
    >"$demo/server.log" 2>&1 &
server_pid=$!
while [[ ! -s "$demo/port" ]]; do
  kill -0 "$server_pid" 2>/dev/null || { cat "$demo/server.log" >&2; exit 1; }
  sleep 0.05
done
"""


def _navigation_record_script(scenario: TerminalCastScenario) -> str:
    setup = (
        _MCP_DEMO_SERVER
        + """
mkdir -p .fast-agent/model-overlays
cat > .fast-agent/model-overlays/docs-demo.yaml <<YAML
name: docs-demo
provider: openai
model: docs-demo
profile: gpt-4o-mini
connection:
  base_url: http://127.0.0.1:$(cat "$demo/port")/v1
  auth: none
YAML
"""
    )
    prepare = "wait_for 'F3 view'\n" + _KEY_STRIP
    if scenario.name != "tui-history":
        prepare += """submit "/mcp connect http://127.0.0.1:$(cat "$demo/port")/mcp?bouquet=ptc --name hf --no-oauth"
wait_for 'hf connected'
"""
    if scenario.name == "tui-history":
        prepare += """submit 'Suggest a title for a trail guide.'
wait_for 'North Ridge on Foot'
submit 'List three things to pack.'
wait_for 'windbreaker'
submit 'Write a one-line introduction.'
wait_for 'above the pines'
caption 'Prompt history' 'Reuse a previous question'
"""
        steps = """sleep 0.9
  press '↑' 'Recall the last prompt' Up
  press '↑' 'Go back one more prompt' Up
  press '↓' 'Move forward' Down
  press '↓' 'Return to the empty draft' Down
  press 'Ctrl+R' 'Search prompt history' C-r
  wait_for 'filter history'
  caption 'trail' 'Filter by a word in the prompt'
  for letter in t r a i l; do
    m send-keys -l -t "$SESSION" "$letter"
    sleep 0.14
  done
  wait_for '1 of 3'
  sleep 1
  press 'Enter' 'Load the match without sending' Enter
  caption 'Edit' 'Add to the draft before sending'
  type_line ' Keep it under five words.'
  wait_for 'guide. Keep it under five words.'
"""
    elif scenario.name == "tui-tools":
        prepare += """submit 'Who am I on Hugging Face?'
wait_for 'Free plan'
caption '/tools select' 'Choose definitions for the next message'
type_line '/tools select'
"""
        steps = """sleep 1
  press 'Enter' 'Open the tool picker' Enter
  wait_for 'searchable'
  press 'Ctrl+F' 'In context: the model has this definition' C-f
  wait_for 'state: in context'
  sleep 0.7
  press 'Ctrl+F' 'Not shown: the model has not seen this definition' C-f
  wait_for 'state: not shown'
  press 'Space' 'Select the image tool without running it' Space
  wait_for 'staged 1'
  sleep 0.7
  press 'Ctrl+F' 'Called: only the profile tool has run' C-f
  wait_for 'state: called'
  sleep 0.7
  press 'Ctrl+F' 'All: the checkmark stays on the image tool' C-f
  press 'Enter' 'Add the tool mention to the draft' Enter
  wait_for '^tool:hf__gr1_z_image_turbo_generate'
  caption 'Draft' 'Edit the message before sending'
  type_line ' Paint a lake at sunrise.'
  wait_for 'Paint a lake at sunrise.'
"""
    else:
        prepare += """caption 'MCP' 'Ask the connected server about your account'
type_line 'Who am I on Hugging Face?'
"""
        steps = """sleep 0.9
  press 'Enter' 'Send the question' Enter
  wait_for 'Free plan'
  sleep 1.3
  press 'Shift+↑' 'Focus the assistant reply' S-Up
  press '↑' 'Focus the tool group' Up
  press 'Enter' 'Show both steps' Enter
  wait_for '2 steps'
  press '↓' 'Select the search' Down
  press 'Enter' 'See the generated search code' Enter
  wait_for 'search_tools('
  sleep 0.8
  caption '↓ × 3' 'Move past the result and stdout to the profile call'
  for i in 1 2 3; do
    sleep 0.5
    m send-keys -t "$SESSION" Down
  done
  sleep 0.7
  press 'Enter' 'See the Python call and returned profile' Enter
  wait_for 'profile = await hf__hf_whoami()'
  sleep 0.8
  press 'Esc' 'Return to the prompt, leaving both steps open' Escape
"""
    return _terminal_demo_record_script(
        scenario, workspace="navigation", setup=setup, prepare=prepare, steps=steps
    )


def _mcp_tool_schema_record_script(scenario: TerminalCastScenario) -> str:
    # Use Live's own transcript navigation: the alternate screen is not in tmux's history.
    return _terminal_demo_record_script(
        scenario,
        workspace="tool-schemas",
        setup=_MCP_DEMO_SERVER,
        prepare="wait_for 'F3 view'\n"
        + _KEY_STRIP
        + """
submit "/mcp connect http://127.0.0.1:$(cat "$demo/port")/mcp --name hf --no-oauth"
wait_for 'hf connected'
caption '/tools' 'Browse the tools on the connected server'
type_line '/tools'
""",
        steps="""sleep 1
  press 'Enter' 'Open the tool list' Enter
  wait_for 'hf__hf_whoami'
  press '↓' 'Preview the image tool' Down
  sleep 0.6
  press '↑' 'Return to the profile tool' Up
  sleep 1
  press 'Esc' 'Return to the prompt without running a tool' Escape
  caption '/tools NAME' 'Inspect one tool by name'
  type_line '/tools hf__hf_whoami'
  press 'Enter' 'Show the declared schema' Enter
  wait_for '0 calls in retained history'
  press 'Page Up' 'Compare the input and structured output schemas' PageUp
  wait_for 'Input schema'
  sleep 2
  press 'Page Down' 'Read the profile fields and their types' PageDown
  wait_for 'Account plan'
  sleep 2
  press 'Page Up' 'Inspecting a definition does not call the tool' PageUp
  wait_for 'Structured output schema'
""",
    )


def _hf_image_generation_record_script(scenario: TerminalCastScenario) -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail

SESSION='{scenario.name}'
ROOT='{ROOT}'
DEMO="$(mktemp -d)"
export TMUX_TMPDIR="$DEMO"
unset TMUX TMUX_PANE

cleanup() {{
  tmux kill-server 2>/dev/null || true
  if [[ -n "${{SERVER_PID:-}}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$DEMO"
}}
trap cleanup EXIT

mkdir -p "$DEMO/home" "$DEMO/work"
demo_env=(env -i "PATH=$PATH" "HOME=$DEMO/home" LANG=C.UTF-8 SHELL=/bin/bash \\
  TERM=xterm-256color COLORTERM=truecolor "TMUX_TMPDIR=$TMUX_TMPDIR" FAST_AGENT_KEYRING_NOTICE=0)
"${{demo_env[@]}}" uv run --no-sync --project "$ROOT" python "$ROOT/scripts/docs_mcp_image_server.py" \\
  --port-file "$DEMO/port" >"$DEMO/server.log" 2>&1 &
SERVER_PID=$!
for _ in {{1..100}}; do
  if [[ -s "$DEMO/port" ]] && curl -fsS "http://127.0.0.1:$(cat "$DEMO/port")/healthz" >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done
PORT="$(cat "$DEMO/port")"
curl -fsS "http://127.0.0.1:$PORT/healthz" >/dev/null

mkdir -p "$DEMO/work/.fast-agent/model-overlays"
cat > "$DEMO/work/.fast-agent/fast-agent.yaml" <<YAML
default_model: studio-demo
mcp:
  diagnostics:
    enabled: true
    timeline:
      steps: 60
      step_seconds: 1
logger:
  terminal_images:
    backend: halfcell
    width: 80
YAML
cat > "$DEMO/work/.fast-agent/model-overlays/studio-demo.yaml" <<YAML
name: studio-demo
provider: openai
model: studio-demo
profile: gpt-4o-mini
connection:
  base_url: http://127.0.0.1:$PORT/v1
  auth: none
YAML

"${{demo_env[@]}}" tmux -f /dev/null new-session -d -s "$SESSION" -c "$DEMO/work" \\
  -x {scenario.cols} -y {scenario.rows} "exec uv run --no-sync --project '$ROOT' {scenario.shell_command}"
tmux set-option -t "$SESSION" status off
tmux set-option -as terminal-features ',xterm-256color:RGB'

send() {{
  tmux send-keys -t "$SESSION" -l "$1"
  sleep 0.30
  tmux send-keys -t "$SESSION" Enter
}}

wait_for_pane() {{
  for _ in {{1..120}}; do
    if tmux capture-pane -p -t "$SESSION" | grep -F -- "$1" >/dev/null; then
      return 0
    fi
    sleep 0.1
  done
  tmux capture-pane -p -t "$SESSION" >"$DEMO/failure"
  return 1
}}

# Attach asciinema after the Live splash has been replaced by the connected transcript.
wait_for_pane 'F3 view'
sleep 0.4
send "/mcp connect http://127.0.0.1:$PORT/mcp --name hf --no-oauth"
wait_for_pane 'hf connected · 2 tools'

drive() {{
  sleep 0.7
  send 'Check the example Hugging Face profile.'
  wait_for_pane 'The fixture profile is' || return
  sleep 0.65
  send '{scenario.prompt}'
  wait_for_pane 'warm light over the ridgeline' || return
  sleep 3
  send '/mcp'
  wait_for_pane 'mcp servers' || return
  sleep 0.45
  tmux send-keys -t "$SESSION" Enter
  wait_for_pane '2026-07-28' || return
  sleep 1.5
  tmux send-keys -t "$SESSION" a
  wait_for_pane 'post sse' || return
  sleep 2.5
}}

(
  if drive; then touch "$DEMO/done"; fi
  tmux detach-client -s "$SESSION"
) &
DRIVER_PID=$!
tmux attach-session -t "$SESSION" || true
wait "$DRIVER_PID"
if [[ ! -f "$DEMO/done" ]]; then
  cat "$DEMO/failure" "$DEMO/server.log" >&2
  exit 1
fi
"""


def _mcp_inspect_legacy_record_script(scenario: TerminalCastScenario) -> str:
    session = f"fast_agent_docs_{scenario.name.replace('-', '_')}"
    return f"""#!/usr/bin/env bash
set -euo pipefail

SESSION='{session}'
ROOT='{ROOT}'
PORT="${{FAST_AGENT_MCP_LEGACY_DEMO_PORT:-43177}}"
DEMO="$(mktemp -d)"
WORK=/tmp/fast-agent-docs-legacy
if ! mkdir -m 700 "$WORK"; then
  rmdir "$DEMO"
  exit 1
fi
mkdir "$DEMO/home"
cd "$WORK"

clean_env() {{
  env -i HOME="$DEMO/home" PATH="$ROOT/.venv/bin:$(dirname "$(command -v uv)"):/usr/bin:/bin" \\
    LANG=C.UTF-8 TERM=xterm-256color COLORTERM=truecolor \\
    FAST_AGENT_HOME="$DEMO/home" FAST_AGENT_KEYRING_NOTICE=0 TMUX_TMPDIR="$DEMO" "$@"
}}

t() {{
  clean_env tmux -f /dev/null -T RGB "$@"
}}

cleanup() {{
  if t has-session -t "$SESSION" 2>/dev/null; then
    # Close Live after the recording's tmux client has detached.
    t send-keys -t "$SESSION" Escape Escape C-c 2>/dev/null || true
    sleep 0.15
    t send-keys -t "$SESSION" C-c 2>/dev/null || true
    for _ in {{1..20}}; do
      if ! t has-session -t "$SESSION" 2>/dev/null; then
        break
      fi
      sleep 0.1
    done
    t kill-server 2>/dev/null || true
  fi
  if [[ -n "${{SERVER_PID:-}}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  rm -rf "$DEMO" "$WORK"
}}
trap cleanup EXIT

type_slow() {{
  local text="$1"
  local i
  for (( i=0; i<${{#text}}; i++ )); do
    t send-keys -l -t "$SESSION" "${{text:i:1}}"
    sleep 0.04
  done
}}

wait_for_pane() {{
  local target="$1"
  local pattern="$2"
  local i pane
  for (( i=0; i<200; i++ )); do
    pane="$(t capture-pane -p -t "$target")" || return 1
    if grep -F "$pattern" <<< "$pane" >/dev/null; then
      return 0
    fi
    sleep 0.1
  done
  t capture-pane -p -t "$target" >&2 || true
  return 1
}}

wait_for_prompt() {{
  wait_for_pane "$SESSION" '❯'
}}

cat > fast-agent.yaml <<YAML
logger:
  level: error
mcp:
  diagnostics:
    enabled: true
    timeline:
      steps: 60
      step_seconds: 1
  servers:
    legacy_remote:
      transport: http
      url: http://127.0.0.1:$PORT/mcp
      protocol_mode: legacy
      ping_interval_seconds: 3
      max_missed_pings: 3
      load_on_start: false
YAML

clean_env env UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never \\
  uv run --no-sync --project "$ROOT" python "$ROOT/scripts/docs_mcp_legacy_server.py" \\
  --port "$PORT" >"$DEMO/server.log" 2>&1 &
SERVER_PID=$!
for _ in {{1..100}}; do
  if clean_env curl -fsS "http://127.0.0.1:$PORT/healthz" >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    cat "$DEMO/server.log" >&2
    exit 1
  fi
  sleep 0.1
done
clean_env curl -fsS "http://127.0.0.1:$PORT/healthz" >/dev/null

t new-session -d -s "$SESSION" -x {scenario.cols} -y {scenario.rows} \\
  'exec {scenario.shell_command}'
t set-option -t "$SESSION" status off

(
  trap 't detach-client -s "$SESSION" 2>/dev/null || true' EXIT
  wait_for_prompt
  sleep 1.1
  type_slow '/mcp attach legacy_remote'
  t send-keys -t "$SESSION" Enter
  wait_for_pane "$SESSION" 'legacy_remote attached'
  sleep 6.25
  type_slow '/mcp'
  t send-keys -t "$SESSION" Enter
  wait_for_pane "$SESSION" 'mcp servers'
  sleep 0.8
  t send-keys -t "$SESSION" Enter
  wait_for_pane "$SESSION" 'Docs Legacy Remote'
  wait_for_pane "$SESSION" 'docs-legacy-session'
  wait_for_pane "$SESSION" 'ping 3s'
  sleep 1.05
  t send-keys -t "$SESSION" a
  wait_for_pane "$SESSION" 'post json'
  wait_for_pane "$SESSION" 'every 3s'
  sleep 2
) &
DRIVER_PID=$!
t attach-session -t "$SESSION"
wait "$DRIVER_PID"
"""


def _elicitation_sandbox_record_script(scenario: TerminalCastScenario) -> str:
    session = f"fast_agent_docs_{scenario.name.replace('-', '_')}"
    server = ROOT / "examples" / "mcp" / "elicitations" / "sandbox_server.py"
    return f"""#!/usr/bin/env bash
set -euo pipefail

SESSION='{session}'
DEMO="$(mktemp -d)"
WORK=/tmp/fast-agent-docs-sandbox
if ! mkdir -m 700 "$WORK"; then
  rmdir "$DEMO"
  exit 1
fi
mkdir "$DEMO/home"
cd "$WORK"

t() {{
  env -i HOME="$DEMO/home" PATH="{ROOT}/.venv/bin:$(dirname "$(command -v uv)"):/usr/bin:/bin" \\
    LANG=C.UTF-8 TERM=xterm-256color COLORTERM=truecolor FAST_AGENT_HOME="$DEMO/home" FAST_AGENT_KEYRING_NOTICE=0 \\
    UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never TMUX_TMPDIR="$DEMO" tmux -f /dev/null -T RGB "$@"
}}

cleanup() {{
  if t has-session -t "$SESSION" 2>/dev/null; then
    # Close Live after the recording's tmux client has detached.
    t send-keys -t "$SESSION" Escape Escape C-c 2>/dev/null || true
    sleep 0.15
    t send-keys -t "$SESSION" C-c 2>/dev/null || true
    for _ in {{1..20}}; do
      if ! t has-session -t "$SESSION" 2>/dev/null; then
        break
      fi
      sleep 0.1
    done
    t kill-server 2>/dev/null || true
  fi
  rm -rf "$DEMO" "$WORK"
}}
trap cleanup EXIT

wait_for_pane() {{
  local pattern="$1"
  local i pane
  for (( i=0; i<200; i++ )); do
    pane="$(t capture-pane -p -t "$SESSION")" || return 1
    if grep -F "$pattern" <<< "$pane" >/dev/null; then
      return 0
    fi
    sleep 0.1
  done
  t capture-pane -p -t "$SESSION" >&2 || true
  return 1
}}

cp '{server}' sandbox_server.py
cat > fast-agent.yaml <<'YAML'
logger:
  level: error
mcp:
  servers:
    sandbox:
      target: "uv run --no-sync --offline --project '{ROOT}' python sandbox_server.py"
      protocol_mode: modern
      elicitation:
        mode: forms
YAML

t new-session -d -s "$SESSION" -x {scenario.cols} -y {scenario.rows} \\
  'exec {scenario.shell_command}'
t set-option -t "$SESSION" status off

(
  trap 't detach-client -s "$SESSION" 2>/dev/null || true' EXIT
  wait_for_pane '❯'
  sleep 1.1
  text='{scenario.prompt}'
  for (( i=0; i<${{#text}}; i++ )); do
    t send-keys -l -t "$SESSION" "${{text:i:1}}"
    sleep 0.035
  done
  t send-keys -t "$SESSION" Enter
  wait_for_pane 'Start t4-small sandbox at $0.40 per hour?'
  sleep 1.2
  t send-keys -t "$SESSION" Left
  wait_for_pane 'eu-west-1'
  sleep 0.7
  t send-keys -t "$SESSION" Tab C-u 2
  sleep 0.7
  t send-keys -t "$SESSION" Tab C-u 1
  sleep 1.2
  t send-keys -t "$SESSION" Enter
  wait_for_pane 'SIMULATED: started sandbox'
  wait_for_pane 'No infrastructure or billing was created.'
  sleep 2
) &
DRIVER_PID=$!
t attach-session -t "$SESSION"
wait "$DRIVER_PID"
"""


def _required_assets() -> list[Path]:
    return [
        VENDOR_ASCIINEMA / "README.md",
        VENDOR_ASCIINEMA / "asciinema-player.css",
        VENDOR_ASCIINEMA / "asciinema-player.min.js",
        VENDOR_ASCIINEMA / "catppuccin.css",
    ]


def list_assets() -> int:
    print("Terminal cast recordings:")
    for cast in _asciinema_index()["casts"]:
        embedded_count = len(cast["embedded"]) if isinstance(cast["embedded"], list) else 0
        recorder = cast["recorder"] or "missing-recorder"
        status = "present" if cast["present"] else "missing"
        print(f"  {recorder:<32} {status:<7} embeds={embedded_count:<2} {cast['path']}")
    print(f"\nIndex: {ASCIINEMA_INDEX.relative_to(ROOT)}")
    return 0


def check() -> int:
    missing = [path for path in _required_assets() if not path.exists()]
    if missing:
        print("Missing docs assets:")
        for path in missing:
            print(f"  - {path.relative_to(ROOT)}")
        return 1

    problems = _asciinema_index_problems()
    if problems:
        print("Asciinema docs asset issues:")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    print("Docs asset support files and asciinema index are current.")
    for cast in _asciinema_index()["casts"]:
        print(f"  {cast['recorder']:<32} {cast['path']}")
    return 0


def build() -> int:
    """Build static assets that do not require external services."""
    _write_asciinema_index()
    return check()


def _record_script(scenario: TerminalCastScenario) -> str:
    if scenario.name in {"tui-history", "tui-transcript", "tui-tools"}:
        return _navigation_record_script(scenario)
    if scenario.name == "model-picker":
        return _model_picker_record_script(scenario)
    if scenario.name == "llamacpp-quickstart":
        return _llamacpp_quickstart_record_script(scenario)
    if scenario.name == "llamacpp-local":
        return _llamacpp_record_script(scenario)
    if scenario.name == "skills-direct-install":
        return _skills_direct_install_record_script(scenario)
    if scenario.name == "skills-slash-commands":
        return _skills_slash_commands_record_script(scenario)
    if scenario.name == "skills-over-mcp":
        return _skills_over_mcp_record_script(scenario)
    if scenario.name == "mcp-tool-schema":
        return _mcp_tool_schema_record_script(scenario)
    if scenario.name == "hf-image-generation":
        return _hf_image_generation_record_script(scenario)
    if scenario.name == "mcp-inspect-legacy":
        return _mcp_inspect_legacy_record_script(scenario)
    if scenario.name == "elicitation-sandbox":
        return _elicitation_sandbox_record_script(scenario)

    # The remaining scenario is tui-shell. Give the app and tmux an isolated
    # environment so local configs, terminal overrides and credentials stay out.
    return f"""#!/usr/bin/env bash
set -euo pipefail

if [[ $# == 0 ]]; then
  scratch="$(mktemp -d -t fa-shell.XXXXXX)"
  mkdir "$scratch/home"
  exec env -i HOME="$scratch/home" PATH="$PATH" SHELL=/bin/bash LANG=C.UTF-8 \\
    TERM=xterm-256color COLORTERM=truecolor TMUX_TMPDIR="$scratch" ROOT='{ROOT}' \\
    FAST_AGENT_HOME="$scratch/home/.fast-agent" FAST_AGENT_KEYRING_NOTICE=0 \\
    GIT_CONFIG_NOSYSTEM=1 bash --noprofile --norc "$0" "$scratch"
fi

scratch="$1"
SESSION=fast_agent_docs_tui_shell

tm() {{ tmux -f /dev/null "$@"; }}
cleanup() {{
  tm kill-server 2>/dev/null || true
  rm -rf "$scratch"
}}
trap cleanup EXIT

wait_for() {{
  local text="$1"
  for _ in {{1..150}}; do
    if tm capture-pane -p -t "$SESSION" | grep -Fq -- "$text"; then
      return 0
    fi
    sleep 0.1
  done
  printf 'Live demo did not show: %s\\n' "$text" >&2
  tm capture-pane -p -t "$SESSION" >&2 || true
  return 1
}}

type_command() {{
  local text="$1" i
  for (( i=0; i<${{#text}}; i++ )); do
    tm send-keys -t "$SESSION" -l "${{text:i:1}}"
    sleep 0.045
  done
  sleep 0.25
  tm send-keys -t "$SESSION" Enter
}}

mkdir -p "$FAST_AGENT_HOME" "$scratch/trail-guide"
printf '{{}}\\n' > "$FAST_AGENT_HOME/fast-agent.yaml"
cd "$scratch/trail-guide"
git init -q -b main
cat > README.md <<'GUIDE'
# North Ridge trail guide

- Distance: 8 km loop
- Start: Alder Creek trailhead
- Season: May–October
GUIDE
git add README.md
git -c user.name='Docs Demo' -c user.email=docs@example.invalid commit -qm 'Add trail guide'
sed -i 's/8 km loop/9 km loop/; s/May–October/June–October/' README.md
printf 'Check signage at the creek crossing.\\n' > field-notes.md

tm new-session -d -s "$SESSION" -x {scenario.cols} -y {scenario.rows} \\
  'exec {scenario.shell_command}'
tm set-option -t "$SESSION" status off
wait_for 'F4 stats'

# Enter the recording on the first useful Live frame, not a setup shell or splash.
tm send-keys -t "$SESSION" -l '! git status -sb'
tm send-keys -t "$SESSION" Enter
wait_for '?? field-notes.md'

(
  trap 'tm detach-client -s "$SESSION" 2>/dev/null || true' EXIT
  for _ in {{1..50}}; do
    if [[ -n "$(tm list-clients -t "$SESSION")" ]]; then
      break
    fi
    sleep 0.1
  done
  sleep 0.9

  type_command '! git diff -- README.md'
  wait_for '+- Season: June–October'
  sleep 1.4

  tm send-keys -t "$SESSION" F4
  wait_for 'No inference requests yet'
  sleep 1.4
  tm send-keys -t "$SESSION" F4
  sleep 0.35

  type_command '!!! git diff --stat'
  wait_for 'copied output into prompt draft'
  sleep 1.4
  # Finish in the editable draft; moving the caret gives playback a reading beat.
  tm send-keys -t "$SESSION" Home
  sleep 0.2
  tm send-keys -t "$SESSION" End
) &
driver_pid=$!
tm attach-session -t "$SESSION"
wait "$driver_pid"
"""


def record(name: str) -> int:
    scenarios = _scenarios()
    scenario = scenarios.get(name)
    if scenario is None:
        print(f"Unknown docs asset scenario: {name}")
        print("Available scenarios: " + ", ".join(sorted(scenarios)))
        return 1

    try:
        require_recording_tools()
    except RuntimeError as exc:
        print(str(exc))
        return 1

    with tempfile.TemporaryDirectory(prefix="fast-agent-docs-assets-") as temp_dir:
        driver = Path(temp_dir) / f"{scenario.name}.sh"
        driver.write_text(_record_script(scenario), encoding="utf-8")
        driver.chmod(0o755)
        record_asciinema_cast(
            output=scenario.output,
            title=scenario.title,
            command=shlex.quote(str(driver)),
            cols=scenario.cols,
            rows=scenario.rows,
            idle_time_limit=scenario.idle_time_limit,
        )
    if name in {
        "tui-history",
        "tui-transcript",
        "tui-tools",
        "model-picker",
        "mcp-tool-schema",
        "llamacpp-quickstart",
        "llamacpp-local",
    }:
        _skip_demo_setup(scenario.output)
    print(f"Recorded {scenario.output.relative_to(ROOT)}")
    return 0


def _skip_demo_setup(path: Path) -> None:
    """Start the v2 replay at tmux attachment, not while seeding the conversation."""
    header, *lines = path.read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    start = events[0][0]
    for event in events:
        event[0] = round(event[0] - start, 6)
    path.write_text(header + "\n" + "".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")


def record_asciinema_cast(
    *,
    output: Path,
    title: str,
    command: str,
    cols: int,
    rows: int,
    idle_time_limit: float = 1.3,
    cwd: Path = ROOT,
    env: dict[str, str] | None = None,
) -> None:
    """Record an asciinema cast using docs-wide defaults and cleanup rules."""
    output.parent.mkdir(parents=True, exist_ok=True)
    # asciinema 2 can exit successfully even if the driver failed. Only replace
    # a published demo after its isolated driver has finished all steps.
    with tempfile.TemporaryDirectory(prefix="fast-agent-record-") as directory:
        recorded = Path(directory) / output.name
        done = Path(directory) / "done"
        subprocess.run(
            [
                "asciinema",
                "rec",
                "--overwrite",
                "--cols",
                str(cols),
                "--rows",
                str(rows),
                "--idle-time-limit",
                str(idle_time_limit),
                "-t",
                title,
                "-c",
                f"({command}) && touch {shlex.quote(str(done))}",
                str(recorded),
            ],
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            check=True,
        )
        if not done.exists():
            raise RuntimeError(f"Recording driver failed for {output.name}")
        _trim_terminal_teardown(recorded)
        shutil.copyfile(recorded, output)


def _is_terminal_teardown_event(line: str) -> bool:
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return False
    if not isinstance(event, list) or len(event) < 3:
        return False
    if event[1] != "o" or not isinstance(event[2], str):
        return False
    output = event[2]
    return (
        "[exited]" in output
        or "[detached" in output
        or "\x1b[?1049l" in output
        or "\u001b[?1049l" in output
        or "\x1b[H\x1b[2J" in output
        or "\u001b[H\u001b[2J" in output
    )


def _trim_terminal_teardown(path: Path) -> None:
    """Remove tmux/asciinema teardown frames so the cast ends on the demo content."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) <= 1:
        return
    header, events = lines[0], lines[1:]
    trimmed = list(events)
    while trimmed and _is_terminal_teardown_event(trimmed[-1]):
        trimmed.pop()
    if len(trimmed) == len(events):
        return
    path.write_text("\n".join([header, *trimmed]) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list")
    subparsers.add_parser("check")
    subparsers.add_parser("build")
    subparsers.add_parser("index")
    record_parser = subparsers.add_parser("record")
    record_parser.add_argument("scenario", choices=sorted(_scenarios()))
    args = parser.parse_args()

    if args.command == "list":
        return list_assets()
    if args.command == "check":
        return check()
    if args.command == "build":
        return build()
    if args.command == "index":
        _write_asciinema_index()
        print(f"Wrote {ASCIINEMA_INDEX.relative_to(ROOT)}")
        return 0
    if args.command == "record":
        status = record(args.scenario)
        if status == 0:
            _write_asciinema_index()
        return status
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
