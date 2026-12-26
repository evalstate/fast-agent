import pytest
from pydantic import ValidationError

from fast_agent.config import RepetitionGuardSettings, Settings
from fast_agent.llm.request_params import RequestParams


def test_repetition_guard_defaults_and_request_veto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REPETITION_GUARD", raising=False)
    monkeypatch.delenv("REPETITION_GUARD__ENABLED", raising=False)
    monkeypatch.delenv("REPETITION_GUARD__MAX_REPLACEMENTS", raising=False)
    monkeypatch.delenv("REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION", raising=False)
    guard = Settings(_env_file=None).repetition_guard

    assert guard.max_replacements == 3
    assert guard.recover_reasoning_exhaustion is True
    assert RequestParams().repetition_guard is None
    assert guard.enabled_for_request(None)
    assert guard.enabled_for_request(True)
    assert not guard.enabled_for_request(False)


def test_repetition_guard_nested_environment_and_global_veto(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("REPETITION_GUARD__ENABLED", "false")
    monkeypatch.setenv("REPETITION_GUARD__MAX_REPLACEMENTS", "2")
    monkeypatch.setenv("REPETITION_GUARD__RECOVER_REASONING_EXHAUSTION", "false")
    guard = Settings(_env_file=None).repetition_guard

    assert guard.max_replacements == 2
    assert guard.recover_reasoning_exhaustion is False
    assert not guard.enabled_for_request(None)
    assert not guard.enabled_for_request(True)


def test_zero_replacements_keeps_detection_enabled() -> None:
    guard = RepetitionGuardSettings(max_replacements=0)

    assert guard.enabled_for_request(None)
    assert guard.max_replacements == 0


@pytest.mark.parametrize("value", [-1, 4, True, False, 1.0, 1.5, "2.0", "true", None])
def test_repetition_guard_rejects_invalid_budget(value: object) -> None:
    with pytest.raises(ValidationError, match="max_replacements"):
        RepetitionGuardSettings.model_validate({"max_replacements": value})
