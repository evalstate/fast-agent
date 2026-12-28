from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

from typer._click.utils import strip_ansi

ROOT = Path(__file__).resolve().parents[2]
DOCS_ASSETS_PATH = ROOT / "scripts" / "docs_assets.py"


def _load_docs_assets() -> Any:
    spec = importlib.util.spec_from_file_location("docs_assets", DOCS_ASSETS_PATH)
    assert spec is not None
    loader = spec.loader
    assert loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["docs_assets"] = module
    loader.exec_module(module)
    return module


docs_assets = _load_docs_assets()


def _cast_output(path: Path) -> str:
    events = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()[1:]
        if line.strip()
    ]
    return "".join(
        event[2]
        for event in events
        if isinstance(event, list)
        and len(event) >= 3
        and event[1] == "o"
        and isinstance(event[2], str)
    )


def test_asciinema_index_is_current() -> None:
    assert docs_assets.asciinema_index_problems() == []


def test_mcp_inspect_cast_shows_modern_progress() -> None:
    modern = _cast_output(ROOT / "docs" / "docs" / "assets" / "tui" / "hf-image-generation.cast")

    modern_plain = strip_ansi(modern).replace("\x1b(B", "")
    assert "hf__hf_whoami" in modern_plain
    assert "The fixture profile is docs-demo." in modern_plain
    image_call = modern_plain.index("hf__gr1_z_image_turbo_generate")
    progress = [
        modern_plain.index(message, image_call)
        for message in ("Preparing canvas", "Rendering the ridgeline", "Finishing reflections")
    ]
    image = modern_plain.index("Image 1", progress[-1])
    assert image_call < progress[0] < progress[1] < progress[2] < image
    # The viewer displays a real color preview, rather than only image metadata.
    assert modern.count("▀") > 500
    assert len(set(re.findall(r"\x1b\[38;2;\d+;\d+;\d+m", modern))) > 100

    assert "2026-07-28 · modern · discover" in modern_plain
    activity = modern_plain.rsplit("16s window", 1)[1]
    assert re.search(r"listen[^\r\n]+?not advertised", activity)
    assert re.search(r"post sse[^\r\n]+?open\s+1\s+—\s+3", activity)
    assert re.search(r"post json[^\r\n]+?open\s+3\s+3\s+0", activity)
    assert re.search(r"tools/call\s+2\b", activity)
    assert all(text not in modern_plain for text in ("HF_TOKEN", "/tmp/", "Traceback", "[detached"))
    assert re.search(r"\bhf_[A-Za-z0-9]{20,}\b", modern) is None


def test_mcp_inspect_legacy_cast_shows_session_and_ping() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "mcp" / "mcp-inspect-legacy.cast"
    plain = strip_ansi(_cast_output(path)).replace("\x1b(B", "")

    assert "Docs Legacy Remote" in plain
    assert "2025-11-25 · forced legacy · initialize" in plain
    assert re.search(r"session\s+docs-legacy-session", plain)
    assert re.search(r"health\s+connected · ping 3s", plain)
    activity = plain.rsplit("24s window", 1)[1]
    assert re.search(r"post json[^\r\n]+\bopen\s+2\s+2\s+1\b", activity)
    assert re.search(r"ping\s+ok\s+every 3s\s+2 ok", activity)
    assert all(text not in plain for text in ("Warning", "Traceback", "[detached", "[exited]"))


def test_elicitation_cast_submits_the_edited_form() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "mcp" / "elicitation-sandbox.cast"
    plain = strip_ansi(_cast_output(path)).replace("\x1b(B", "")
    form = plain.index("sandbox needs input")
    result = plain.index("SIMULATED: started sandbox", form)

    assert "eu-west-1" in plain[form:result]
    assert re.search(r"Duration Hours\s+2\b", plain[form:result])
    assert re.search(r"Maximum budget \(USD\)\s+1\b", plain[form:result])
    assert re.search(r"Maximum cost:\s+\$0\.80", plain[result:])
    assert "No infrastructure or billing was created." in plain[result:]
    assert all(text not in plain for text in ("Traceback", "[detached", "[exited]"))


def test_mcp_inspect_recorders_use_high_resolution_timelines() -> None:
    scenarios = docs_assets._scenarios()

    modern_script = docs_assets._record_script(scenarios["hf-image-generation"])
    legacy_script = docs_assets._record_script(scenarios["mcp-inspect-legacy"])

    for script in (modern_script, legacy_script):
        assert "steps: 60" in script
        assert "step_seconds: 1" in script

    assert "wait_for_prompt" in legacy_script
    assert """wait_for_pane "$SESSION" 'Docs Legacy Remote'""" in legacy_script


def test_history_replay_loads_and_edits_an_earlier_prompt() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "tui" / "tui-history.cast"
    plain = strip_ansi(_cast_output(path)).replace("\x1b(B", "")
    search = plain.index("type to filter history")
    match = plain.index("1 of 3", search)
    assert "Suggest a title for a trail guide. Keep it under five words." in plain[match:]


def test_transcript_replay_exposes_both_sandbox_steps() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "tui" / "tui-transcript.cast"
    plain = strip_ansi(_cast_output(path)).replace("\x1b(B", "")
    group = plain.index("2 steps")
    search = plain.index('search_tools(query="whoami"', group)
    profile = plain.index("await hf__hf_whoami()", search)
    assert '"username": "docs-demo"' in plain[profile:]


def test_tool_picker_replay_ends_with_a_draft_not_a_tool_call() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "tui" / "tui-tools.cast"
    plain = strip_ansi(_cast_output(path)).replace("\x1b(B", "")
    shown = plain.index("filter · in context")
    hidden = plain.index("filter · not shown", shown)
    called = plain.index("filter · called", hidden)
    assert "hf__hf_whoami" in plain[shown:hidden]
    assert "staged 1" in plain[hidden:called]
    assert "hf__hf_whoami" in plain[called:]
    assert plain.rstrip().endswith("^tool:hf__gr1_z_image_turbo_generate Paint a lake at sunrise.")


def test_model_picker_replay_saves_the_tuned_model() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "models" / "model-picker.cast"
    plain = strip_ansi(_cast_output(path)).replace("\x1b(B", "")
    tune = plain.index("tune model")
    save = plain.index("Save as", tune)
    assert "89,600 tokens" in plain[tune:save]
    assert "1 saved" in plain[save:]
    assert "sol-focus" in plain[save:]
    assert "reasoning=xhigh&context_window=128000&compact_at=0.7" in plain[save:]


def test_llamacpp_quickstart_discovers_a_model_without_the_picker() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "models" / "llamacpp-quickstart.cast"
    plain = strip_ansi(_cast_output(path)).replace("\x1b(B", "")
    discovered = plain.index("Local llama.cpp:", plain.index("fast-agent local"))
    prompt = plain.index("capital of Italy", discovered)
    assert "Rome" in plain[prompt:]
    assert "My Models" not in plain


def test_llamacpp_replay_connects_by_url_and_gets_a_reply() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "models" / "llamacpp-local.cast"
    plain = strip_ansi(_cast_output(path)).replace("\x1b(B", "")
    connect = plain.index("Endpoint URL", plain.index("My Models"))
    discover = plain.index("Discovered models", connect)
    assert "localhost:19931" in plain[connect:discover]
    prompt = plain.index("Good morning", discover)
    assert "buongiorno" in plain[prompt:].lower()
    assert " out · ctx" in plain[prompt:]


def test_mcp_tool_schema_cast_shows_declared_output_schema() -> None:
    path = ROOT / "docs" / "docs" / "assets" / "tui" / "mcp-tool-schema.cast"
    output = _cast_output(path)
    plain = strip_ansi(output).replace("\x1b(B", "")
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()[1:]]
    duration = events[-1][0]
    assert isinstance(duration, int | float)
    final_output = "".join(
        event[2]
        for event in events
        if isinstance(event, list)
        and len(event) >= 3
        and event[1] == "o"
        and isinstance(event[0], int | float)
        and event[0] >= duration - 3.1
        and isinstance(event[2], str)
    )
    final_plain = strip_ansi(final_output).replace("\x1b(B", "")

    assert "hf connected · 2 tools" in plain
    assert "hf__gr1_z_image_turbo_generate" in plain
    assert "/tools hf__hf_whoami" in plain
    assert "Account plan" in plain
    assert "Tool schema: hf__hf_whoami" in plain
    assert "Input schema" in plain
    assert "Structured output schema" in plain
    assert "Supplied by the MCP tool declaration." in plain
    assert "Traceback" not in plain
    assert "Tool not found" not in plain
    assert duration >= 15
    assert "Structured output schema" in final_plain
    assert "Supplied by the MCP tool declaration." in final_plain


def test_asciinema_index_covers_all_committed_casts() -> None:
    index = json.loads(
        (ROOT / "docs" / "docs" / "assets" / "asciinema-index.json").read_text(encoding="utf-8")
    )
    indexed_paths = {entry["path"] for entry in index["casts"]}
    committed_paths = {
        str(path.relative_to(ROOT)) for path in (ROOT / "docs" / "docs" / "assets").rglob("*.cast")
    }

    assert indexed_paths == committed_paths


def test_asciinema_index_entries_have_record_commands_and_embeds() -> None:
    index = json.loads(
        (ROOT / "docs" / "docs" / "assets" / "asciinema-index.json").read_text(encoding="utf-8")
    )
    for entry in index["casts"]:
        assert entry["present"] is True
        assert entry["record_command"]
        assert entry["embedded"], entry["path"]
        assert entry["width"] > 0
        assert entry["height"] > 0
        assert entry["problems"] == []


def test_embedded_casts_have_visible_posters_and_clean_playback() -> None:
    for path, embeds in docs_assets._embedded_casts().items():
        lines = (ROOT / path).read_text(encoding="utf-8").splitlines()
        events = [json.loads(line) for line in lines[1:]]
        assert events and all(event[1] == "o" for event in events), path
        output = "".join(event[2] for event in events)
        assert "Traceback (most recent call last)" not in output, path
        assert "[exited]" not in output and "[detached" not in output, path
        assert "\x1b[?1049l" not in events[-1][2], path
        for embed in embeds:
            poster = embed["poster"]
            assert poster and poster.startswith("npt:"), embed
            minutes, seconds = poster.removeprefix("npt:").split(":")
            timestamp = int(minutes) * 60 + float(seconds)
            assert events[0][0] <= timestamp <= events[-1][0], embed
            preview = "".join(text for time, _, text in events if time <= timestamp)
            assert strip_ansi(preview).strip(), embed
