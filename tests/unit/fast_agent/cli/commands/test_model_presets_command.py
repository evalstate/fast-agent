import json

import pytest
from typer.testing import CliRunner

from fast_agent.cli.commands import model as model_command
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider_types import Provider


def test_model_presets_filters_by_provider_json() -> None:
    result = CliRunner().invoke(
        model_command.app,
        ["presets", "--provider", "anthropic", "--json"],
    )

    assert result.exit_code == 0, result.output
    rows = json.loads(result.output)

    assert rows
    assert {row["provider"] for row in rows} == {"anthropic"}
    opus = next(row for row in rows if row["alias"] == "opus")
    assert opus["model"] == ModelFactory.parse_model_string("opus").model_name


def test_model_presets_provider_filter_normalizes_aliases() -> None:
    assert model_command._model_presets_provider_filter("  HuggingFace  ") == Provider.HUGGINGFACE


def test_google_vertex_presets_distinguish_adc_from_api_keys() -> None:
    result = CliRunner().invoke(
        model_command.app,
        ["presets", "--provider", "googlevertex", "--json"],
    )

    assert result.exit_code == 0, result.output
    rows = {row["alias"]: row for row in json.loads(result.output)}
    hydrogen = rows["google-vertex.hydrogen"]
    assert hydrogen["provider"] == "google-vertex"
    assert hydrogen["expanded"] == "google-vertex.gemini-4-hydrogen"
    assert hydrogen["key_status"] == "unchecked"
    assert "ADC (not checked)" in hydrogen["key_status_text"]


def test_model_presets_text_shows_downstream_model() -> None:
    result = CliRunner().invoke(
        model_command.app,
        ["presets", "--provider", "responses"],
    )

    assert result.exit_code == 0, result.output
    assert "Model presets (responses)" in result.output
    assert "gpt55" in result.output
    assert "responses.gpt-5.5" in result.output


def test_model_presets_json_preserves_query_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        ModelFactory,
        "get_runtime_presets",
        lambda: {"planned": "responses.gpt-5.5?reasoning=medium"},
    )

    result = CliRunner().invoke(
        model_command.app,
        ["presets", "--provider", "responses", "--json"],
    )

    assert result.exit_code == 0, result.output
    rows = json.loads(result.output)
    assert len(rows) == 1
    assert rows[0]["alias"] == "planned"
    assert rows[0]["provider"] == "responses"
    assert rows[0]["model"] == "gpt-5.5"
    assert rows[0]["expanded"] == "responses.gpt-5.5?reasoning=medium"


@pytest.mark.parametrize("provider_args", [(), ("--provider", "anthropicvertex")])
def test_anthropic_vertex_presets_report_unchecked_adc_without_probing(
    monkeypatch: pytest.MonkeyPatch, provider_args: tuple[str, ...]
) -> None:
    def unexpected_probe(*args: object, **kwargs: object) -> None:
        pytest.fail("Listing presets must not probe ADC or gcloud")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "direct-api-key-not-for-vertex")
    monkeypatch.setenv("ANTHROPIC_VERTEX_PROJECT_ID", "project")
    monkeypatch.setattr("google.auth.default", unexpected_probe)
    monkeypatch.setattr("shutil.which", unexpected_probe)

    result = CliRunner().invoke(model_command.app, ["presets", *provider_args, "--json"])

    assert result.exit_code == 0, result.output
    rows = json.loads(result.output)
    if provider_args:
        assert {row["provider"] for row in rows} == {"anthropic-vertex"}
    sonnet = next(row for row in rows if row["alias"] == "anthropic-vertex.sonnet")
    assert sonnet["provider"] == "anthropic-vertex"
    assert sonnet["key_status"] == "unchecked"
    assert "ADC (not checked)" in sonnet["key_status_text"]
    assert "direct-api-key-not-for-vertex" not in result.output
