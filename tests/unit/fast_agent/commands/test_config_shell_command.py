from pathlib import Path
from typing import Any

import pytest

from fast_agent.cli.commands import config as config_command
from fast_agent.cli.commands.config import (
    _build_shell_form,
    _normalize_shell_updates,
)
from fast_agent.config import ShellSettings
from fast_agent.constants import (
    DEFAULT_PROCESS_POLL_MAX_WAIT_SECONDS,
    MAX_FOREGROUND_AUTO_AWAIT_SECONDS,
    MAX_PROCESS_POLL_WAIT_SECONDS,
)
from fast_agent.human_input.form_fields import EnumField, FormSchema, IntegerField


def test_build_shell_form_uses_minus_one_sentinel_for_show_all_lines() -> None:
    schema = _build_shell_form(ShellSettings(output_display_lines=None))
    field = schema.fields["output_display_lines"]
    assert isinstance(field, IntegerField)
    assert field.title == "Output Display Lines"
    assert field.default == -1
    assert field.minimum == -1
    assert field.description is not None
    assert "-1 = show all" in field.description
    assert "0 = show none" in field.description


def test_build_shell_form_includes_write_text_file_mode_field() -> None:
    schema = _build_shell_form(ShellSettings(write_text_file_mode="off"))
    mode_field = schema.fields["write_text_file_mode"]
    assert isinstance(mode_field, EnumField)
    assert mode_field.title == "Write Text File Mode"
    assert mode_field.default == "off"
    assert "apply_patch" in mode_field.choices
    assert "edit_file" in mode_field.choices


@pytest.mark.parametrize(
    ("field_name", "expected_default", "exact_maximum"),
    [
        pytest.param("retained_output_max_bytes", 2 * 1024 * 1024, None, id="retained-quota"),
        pytest.param("durable_output_max_bytes", 2 * 1024 * 1024, None, id="durable-quota"),
        pytest.param(
            "process_poll_max_wait_seconds",
            DEFAULT_PROCESS_POLL_MAX_WAIT_SECONDS,
            MAX_PROCESS_POLL_WAIT_SECONDS,
            id="process-poll-wait-ceiling",
        ),
    ],
)
def test_build_shell_form_integer_field_bounds(
    field_name: str,
    expected_default: int,
    exact_maximum: int | None,
) -> None:
    schema = _build_shell_form(ShellSettings())
    field = schema.fields[field_name]
    assert isinstance(field, IntegerField)
    assert field.default == expected_default
    assert field.maximum is not None
    if exact_maximum is not None:
        assert field.maximum == exact_maximum
    else:
        assert field.maximum >= expected_default


def test_foreground_auto_await_setting_has_bounded_zero_opt_out() -> None:
    schema = _build_shell_form(ShellSettings())
    field = schema.fields["foreground_auto_await_max_seconds"]
    assert isinstance(field, IntegerField)
    assert field.default == 30
    assert field.minimum == 0
    assert field.maximum == MAX_FOREGROUND_AUTO_AWAIT_SECONDS

    assert ShellSettings(foreground_auto_await_max_seconds=0).foreground_auto_await_max_seconds == 0
    assert (
        ShellSettings.model_validate(
            {"foreground_auto_await_max_seconds": "4m"}
        ).foreground_auto_await_max_seconds
        == 240
    )
    assert (
        ShellSettings(
            foreground_auto_await_max_seconds=MAX_FOREGROUND_AUTO_AWAIT_SECONDS
        ).foreground_auto_await_max_seconds
        == MAX_FOREGROUND_AUTO_AWAIT_SECONDS
    )
    with pytest.raises(ValueError):
        ShellSettings(foreground_auto_await_max_seconds=MAX_FOREGROUND_AUTO_AWAIT_SECONDS + 1)
    for bad_value in (True, -0.1, 0.9, 1.1):
        with pytest.raises(
            TypeError,
            match="foreground_auto_await_max_seconds must be an integer",
        ):
            ShellSettings.model_validate({"foreground_auto_await_max_seconds": bad_value})


def test_shell_settings_rejects_managed_process_wait_above_ceiling() -> None:
    assert (
        ShellSettings(
            process_poll_max_wait_seconds=MAX_PROCESS_POLL_WAIT_SECONDS
        ).process_poll_max_wait_seconds
        == MAX_PROCESS_POLL_WAIT_SECONDS
    )
    with pytest.raises(ValueError):
        ShellSettings(process_poll_max_wait_seconds=MAX_PROCESS_POLL_WAIT_SECONDS + 1)


@pytest.mark.parametrize(
    ("raw_input", "expected_present", "expected_absent"),
    [
        pytest.param(
            {"timeout_seconds": 90, "warning_interval_seconds": 30, "output_display_lines": -1},
            {"output_display_lines": None},
            (),
            id="show-all-lines-sentinel",
        ),
        pytest.param(
            {"output_display_lines": 0},
            {"output_display_lines": 0},
            (),
            id="show-no-lines",
        ),
        pytest.param(
            {"output_display_lines": 12},
            {"output_display_lines": 12},
            (),
            id="show-positive-lines",
        ),
        pytest.param(
            {"timeout_seconds": True, "warning_interval_seconds": False},
            {},
            ("timeout_seconds", "warning_interval_seconds"),
            id="rejects-boolean-timeouts",
        ),
        pytest.param(
            {"foreground_auto_await_max_seconds": 0},
            {"foreground_auto_await_max_seconds": 0},
            (),
            id="preserves-foreground-auto-await-opt-out",
        ),
        pytest.param(
            {"enable_read_text_file": False, "write_text_file_mode": "off"},
            {"enable_read_text_file": False, "write_text_file_mode": "off"},
            (),
            id="persists-filesystem-toggles",
        ),
        pytest.param(
            {
                "retain_truncated_output": False,
                "retained_output_max_bytes": 4 * 1024 * 1024,
                "durable_output_max_bytes": 8 * 1024 * 1024,
                "prefer_local_shell": True,
            },
            {
                "retain_truncated_output": False,
                "retained_output_max_bytes": 4 * 1024 * 1024,
                "durable_output_max_bytes": 8 * 1024 * 1024,
                "prefer_local_shell": True,
            },
            (),
            id="persists-retained-output-settings",
        ),
        pytest.param(
            {"enable_read_text_file": True, "write_text_file_mode": "ON"},
            {"write_text_file_mode": "on"},
            (),
            id="normalizes-uppercase-write-mode",
        ),
        pytest.param(
            {"enable_read_text_file": True, "write_text_file_mode": "apply_patch"},
            {"write_text_file_mode": "apply_patch"},
            (),
            id="accepts-apply-patch-mode",
        ),
        pytest.param(
            {"enable_read_text_file": True, "write_text_file_mode": "yes"},
            {"write_text_file_mode": "on"},
            (),
            id="uses-shared-write-mode-aliases",
        ),
        pytest.param(
            {"enable_read_text_file": True, "write_text_file_mode": "sometimes"},
            {"write_text_file_mode": "auto"},
            (),
            id="defaults-invalid-write-mode-to-auto",
        ),
    ],
)
def test_normalize_shell_updates(
    raw_input: dict[str, Any],
    expected_present: dict[str, Any],
    expected_absent: tuple[str, ...],
) -> None:
    payload: dict[str, Any] = {
        "output_display_lines": -1,
        "output_byte_limit": 0,
        "show_bash": True,
        **raw_input,
    }
    updates = _normalize_shell_updates(payload)
    for key, expected_value in expected_present.items():
        assert updates[key] == expected_value
    for key in expected_absent:
        assert key not in updates


def test_shell_config_save_preserves_fields_omitted_from_form(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(
        """
shell_execution:
  tool_profile: native  # custom profile
  retained_output_temp_directory: /private/spools
  running_output_byte_limit: 7001
  show_bash: false
""".lstrip(),
        encoding="utf-8",
    )

    def submit_defaults(schema: FormSchema, **kwargs: object) -> dict[str, object]:
        del kwargs
        return {
            name: field.default
            for name, field in schema.fields.items()
            if field.default is not None
        }

    monkeypatch.setattr(config_command, "form_sync", submit_defaults)

    config_command.config_shell(config_path)

    saved, _ = config_command._load_config(config_path)
    shell = saved["shell_execution"]
    assert shell["tool_profile"] == "native"
    assert "# custom profile" in config_path.read_text(encoding="utf-8")
    assert shell["retained_output_temp_directory"] == "/private/spools"
    assert "output_byte_limit" not in shell
    assert shell["running_output_byte_limit"] == 7001
    assert shell["show_bash"] is False


def test_shell_config_explicit_limit_matching_the_fallback_is_saved(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FAST_AGENT_HOME", raising=False)

    def set_limit(schema: FormSchema, **kwargs: object) -> dict[str, object]:
        del kwargs
        assert schema.fields["output_byte_limit"].default is None
        return {name: field.default for name, field in schema.fields.items()} | {
            "output_byte_limit": 16000
        }

    monkeypatch.setattr(config_command, "form_sync", set_limit)
    config_command.config_shell()
    saved, _ = config_command._load_config()
    assert saved == {"shell_execution": {"output_byte_limit": 16000}}
    settings = ShellSettings(**saved["shell_execution"])
    assert settings.output_byte_limit_selection == "explicit"


@pytest.mark.parametrize(
    ("raw_mode", "expected_mode"),
    [
        pytest.param(False, "off", id="yaml-false"),
        pytest.param(True, "on", id="yaml-true"),
        pytest.param("enable", "on", id="alias-enable"),
        pytest.param("disable", "off", id="alias-disable"),
        pytest.param("apply_patch", "apply_patch", id="apply-patch"),
        pytest.param("edit_file", "edit_file", id="edit-file"),
    ],
)
def test_shell_settings_write_text_file_mode_validation(
    raw_mode: object, expected_mode: str
) -> None:
    settings = ShellSettings.model_validate({"write_text_file_mode": raw_mode})
    assert settings.write_text_file_mode == expected_mode
