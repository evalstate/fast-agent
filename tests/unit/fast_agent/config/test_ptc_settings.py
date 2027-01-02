"""User-wide defaults for checked session helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from fast_agent.config import get_settings

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr("fast_agent.config._settings", None)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "user"))
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)
    monkeypatch.delenv("PTC__ENABLED", raising=False)
    monkeypatch.delenv("LOCAL_PTC_DEFAULT", raising=False)
    monkeypatch.setenv("PTC__FUNCTION_PERSISTENCE", "session")
    return tmp_path / "fast-agent.yaml"


def test_environment_can_disable_session_helpers(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PTC__FUNCTION_PERSISTENCE", "off")
    project.write_text("ptc: {enabled: true}")
    ptc = get_settings(config_path=project).ptc
    assert ptc.enabled and not ptc.allows_session_helpers


def test_environment_default_does_not_force_ptc(project: Path) -> None:
    project.write_text("ptc: {search: false}")
    ptc = get_settings(config_path=project).ptc
    assert ptc.function_persistence == "session"
    assert ptc.enabled is None and not ptc.search


@pytest.mark.parametrize(
    "setting",
    [
        "enabled: false",
        'enabled: "${LOCAL_PTC_DEFAULT:false}"',
        "type_check: false",
        "function_names: profile",
        "function_persistence: off",
    ],
)
def test_local_opt_out_beats_environment_default(project: Path, setting: str) -> None:
    project.write_text(f"ptc: {{{setting}}}")
    assert get_settings(config_path=project).ptc.function_persistence == "off"


def test_explicit_incompatible_project_opt_in_is_still_an_error(project: Path) -> None:
    project.write_text("ptc: {enabled: false, function_persistence: session}")
    with pytest.raises(ValueError, match="function_persistence"):
        get_settings(config_path=project)


def test_user_home_does_not_layer_ptc_over_project(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PTC__FUNCTION_PERSISTENCE")
    home = project.parent / "user" / ".fast-agent"
    home.mkdir(parents=True)
    (home / "fast-agent.yaml").write_text("ptc: {enabled: true, function_persistence: session}")
    project.write_text("ptc: {enabled: true}")
    assert get_settings().ptc.function_persistence == "auto"
    assert get_settings(home=home).ptc.function_persistence == "session"
