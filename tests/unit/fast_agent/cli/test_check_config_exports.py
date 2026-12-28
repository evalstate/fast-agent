"""Architecture, export, type-hint, and seam contracts for `check_config` and `cli.checks`."""

import ast
import inspect
import json
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import is_dataclass
from io import StringIO
from operator import attrgetter
from pathlib import Path
from typing import Any, get_type_hints

import pytest
from rich.console import Console

import fast_agent.cli.checks as cli_checks
from fast_agent.cli.checks import (
    CheckSummaryReport,
    ConfigParseDiagnostic,
    collect_check_summary,
    collect_config_summary,
    collect_model_secret_requirements,
    collect_models_overview,
    collect_provider_model_catalog,
    render_check_summary,
)
from fast_agent.cli.commands import check_config
from fast_agent.core.exceptions import ConfigFileError

CHECKS_DIR = Path(cli_checks.__file__).resolve().parent
COLLECTOR_AND_RECORD_MODULES = (
    "records",
    "text_utils",
    "config_checks",
    "provider_checks",
    "model_checks",
    "summary_checks",
)
COLLECTOR_MODULES = (
    "config_checks",
    "provider_checks",
    "model_checks",
    "summary_checks",
)


def _imported_modules(module_path: Path) -> set[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            imports.add(node.module)
    return imports


def test_checks_collectors_and_records_do_not_depend_on_ui_or_renderers() -> None:
    forbidden_prefixes = (
        "rich",
        "typer",
        "fast_agent.ui",
        "fast_agent.cli.checks.renderers",
        "fast_agent.cli.commands.check_config",
    )
    for module_name in COLLECTOR_AND_RECORD_MODULES:
        imported = _imported_modules(CHECKS_DIR / f"{module_name}.py")
        violations = sorted(
            target
            for target in imported
            if any(
                target == prefix or target.startswith(f"{prefix}.") for prefix in forbidden_prefixes
            )
        )
        assert not violations, f"{module_name}.py has forbidden imports: {violations}"


def test_checks_renderers_consume_records_without_importing_collectors() -> None:
    imported = _imported_modules(CHECKS_DIR / "renderers.py")
    forbidden = {f"fast_agent.cli.checks.{name}" for name in COLLECTOR_MODULES}
    forbidden.add("fast_agent.cli.commands.check_config")
    violations = sorted(imported & forbidden)
    assert not violations, f"renderers.py must not import collectors: {violations}"


def test_checks_internal_module_graph_is_acyclic() -> None:
    all_modules = (*COLLECTOR_AND_RECORD_MODULES, "renderers")
    prefix = "fast_agent.cli.checks."
    graph: dict[str, set[str]] = {}
    for module_name in all_modules:
        imported = _imported_modules(CHECKS_DIR / f"{module_name}.py")
        graph[module_name] = {
            target.removeprefix(prefix).split(".", 1)[0]
            for target in imported
            if target.startswith(prefix)
        } & set(all_modules)

    visiting: set[str] = set()
    visited: set[str] = set()

    def _visit(node: str) -> None:
        assert node not in visiting, f"Cycle detected involving {node}"
        if node in visited:
            return
        visiting.add(node)
        for neighbor in graph[node]:
            _visit(neighbor)
        visiting.remove(node)
        visited.add(node)

    for module_name in all_modules:
        _visit(module_name)


def test_leaf_checks_imports_remain_lightweight_in_fresh_process() -> None:
    probe_code = """
import sys
import fast_agent.cli.checks.records
import fast_agent.cli.checks.text_utils

forbidden_prefixes = (
    "rich",
    "typer",
    "fast_agent.ui",
    "fast_agent.cli.checks.renderers",
    "fast_agent.cli.checks.config_checks",
    "fast_agent.cli.checks.provider_checks",
    "fast_agent.cli.checks.model_checks",
    "fast_agent.cli.checks.summary_checks",
)
loaded = sorted(
    name for name in sys.modules
    if any(name == prefix or name.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
)
assert not loaded, f"Unexpected eager imports: {loaded}"
"""
    result = subprocess.run(
        [sys.executable, "-c", probe_code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_exported_types_and_functions_preserve_runtime_type_hints() -> None:
    for module in (check_config, cli_checks):
        for name in module.__all__:
            obj = attrgetter(name)(module)
            if inspect.isfunction(obj) or is_dataclass(obj):
                hints = get_type_hints(obj)
                assert isinstance(hints, dict), name


def test_collectors_perform_no_console_rendering_and_renderers_target_explicit_console(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ambient_buffer = StringIO()
    monkeypatch.setattr(
        check_config,
        "console",
        Console(file=ambient_buffer, force_terminal=False, width=100),
    )

    bad_config = tmp_path / "broken.yaml"
    bad_config.write_text("mcp: [unterminated\n", encoding="utf-8")

    diagnostic = collect_config_summary(bad_config)
    assert isinstance(diagnostic, ConfigParseDiagnostic)
    assert diagnostic.summary["status"] == "error"
    assert diagnostic.parse_error is not None

    home = tmp_path / ".fast-agent"
    home.mkdir()
    summary_report = collect_check_summary(home=home, cwd=tmp_path)
    assert isinstance(summary_report, CheckSummaryReport)
    overview_report = collect_models_overview(home=home, cwd=tmp_path)
    catalog_report = collect_provider_model_catalog("zai", home=home, cwd=tmp_path)
    secrets_report = collect_model_secret_requirements("sonnet", home=home, cwd=tmp_path)
    assert overview_report.provider_rows
    assert catalog_report.curated_rows
    assert secrets_report.unique_secret_envs == ["ANTHROPIC_API_KEY"]

    # The checks collector modules themselves perform no Rich/console rendering.
    assert ambient_buffer.getvalue() == ""

    render_buffer = StringIO()
    custom_console = Console(file=render_buffer, force_terminal=False, width=100)
    render_check_summary(summary_report, out_console=custom_console)
    rendered = render_buffer.getvalue()
    assert "Application Settings" in rendered
    assert "API Keys" in rendered


def test_check_config_console_monkeypatch_seam_redirects_summary_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / ".fast-agent"
    home.mkdir()
    monkeypatch.chdir(tmp_path)

    buffer = StringIO()
    monkeypatch.setattr(
        check_config,
        "console",
        Console(file=buffer, force_terminal=False, width=100),
    )

    check_config.show_check_summary(home=home)
    output = buffer.getvalue()
    assert "Application Settings" in output
    assert "Environments" in output


def test_check_config_dependency_monkeypatch_seams_apply_across_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / ".fast-agent"
    home.mkdir()
    monkeypatch.chdir(tmp_path)

    calls: list[str] = []
    fake_config_path = tmp_path / "patched-config.yaml"
    fake_secrets_path = tmp_path / "patched-secrets.yaml"

    def fake_find_config_files(
        start_path: Path,
        home: Path | None = None,
    ) -> dict[str, Path | None]:
        calls.append("find_config_files")
        return {"config": fake_config_path, "secrets": fake_secrets_path}

    def fake_get_config_summary(config_path: Path | None) -> dict[str, Any]:
        assert config_path == fake_config_path
        calls.append("get_config_summary")
        return {
            "status": "parsed",
            "error": None,
            "default_model": "patched-default-model",
            "logger": {},
            "timeline": {"enabled": True, "steps": 10, "step_seconds": 15},
            "mcp_servers": [],
            "skills_directories": None,
        }

    def fake_get_secrets_summary(secrets_path: Path | None) -> dict[str, Any]:
        assert secrets_path == fake_secrets_path
        calls.append("get_secrets_summary")
        return {"status": "parsed", "error": None, "secrets": {"anthropic": {"api_key": "patched"}}}

    def fake_check_api_keys(
        secrets_summary: Mapping[str, Any],
        config_summary: Mapping[str, Any],
    ) -> dict[str, dict[str, str]]:
        assert secrets_summary["status"] == "parsed"
        assert config_summary["default_model"] == "patched-default-model"
        calls.append("check_api_keys")
        return {
            "anthropic": {"env": "...env55", "config": "...cfg99"},
            "openai": {"env": "", "config": ""},
        }

    monkeypatch.setattr(check_config, "find_config_files", fake_find_config_files)
    monkeypatch.setattr(check_config, "get_config_summary", fake_get_config_summary)
    monkeypatch.setattr(check_config, "get_secrets_summary", fake_get_secrets_summary)
    monkeypatch.setattr(check_config, "check_api_keys", fake_check_api_keys)

    expected_cycle = [
        "find_config_files",
        "get_config_summary",
        "get_secrets_summary",
        "check_api_keys",
    ]

    summary_buffer = StringIO()
    monkeypatch.setattr(
        check_config,
        "console",
        Console(file=summary_buffer, force_terminal=False, width=120),
    )
    calls.clear()
    check_config.show_check_summary(home=home)
    assert calls == expected_cycle
    summary_out = summary_buffer.getvalue()
    assert "patched-default-model" in summary_out
    assert "...cfg99" in summary_out

    overview_buffer = StringIO()
    monkeypatch.setattr(
        check_config,
        "console",
        Console(file=overview_buffer, force_terminal=False, width=120),
    )
    calls.clear()
    check_config.show_models_overview(home=home)
    assert calls == expected_cycle
    assert "anthropic" in overview_buffer.getvalue()

    secrets_buffer = StringIO()
    monkeypatch.setattr(
        check_config,
        "console",
        Console(file=secrets_buffer, force_terminal=False, soft_wrap=True),
    )
    calls.clear()
    check_config.show_model_secret_requirements("sonnet", home=home, json_output=True)
    assert calls == expected_cycle
    parsed_secret_payload = json.loads(secrets_buffer.getvalue())
    assert parsed_secret_payload["resolved"][0]["local_env_present"] is True
    assert parsed_secret_payload["resolved"][0]["local_config_present"] is True


def test_malformed_yaml_emits_parse_diagnostic_before_config_file_error_in_model_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = tmp_path / ".fast-agent"
    home.mkdir()
    (tmp_path / "fastagent.config.yaml").write_text("mcp: [unterminated\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    overview_buffer = StringIO()
    monkeypatch.setattr(
        check_config,
        "console",
        Console(file=overview_buffer, force_terminal=False, width=120),
    )
    with pytest.raises(ConfigFileError):
        check_config.show_models_overview(home=home)
    assert "Error parsing configuration file:" in overview_buffer.getvalue()

    secrets_buffer = StringIO()
    monkeypatch.setattr(
        check_config,
        "console",
        Console(file=secrets_buffer, force_terminal=False, width=120),
    )
    with pytest.raises(ConfigFileError):
        check_config.show_model_secret_requirements("sonnet", home=home)
    assert "Error parsing configuration file:" in secrets_buffer.getvalue()
