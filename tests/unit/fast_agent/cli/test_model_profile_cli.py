"""Contract tests for --model-profile CLI sugar and --local query forwarding."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import httpx
import pytest
from typer.testing import CliRunner

from fast_agent.cli import __main__ as cli_main
from fast_agent.cli.commands import acp as acp_command
from fast_agent.cli.commands import batch as batch_command
from fast_agent.cli.commands import check_config as check_command
from fast_agent.cli.commands import go as go_command
from fast_agent.cli.commands import serve as serve_command
from fast_agent.cli.constants import (
    GO_SPECIFIC_OPTIONS,
    LONG_OPTIONS_WITH_VALUES,
    MODEL_PICKER_SENTINEL,
)
from fast_agent.cli.runtime.program_resume import _replay_args
from fast_agent.core.fastagent import FastAgent
from fast_agent.llm.llamacpp_discovery import (
    LlamaCppDiscoveredModel,
    LlamaCppDiscoveryCatalog,
    LlamaCppModelListing,
    LlamaCppServerEndpoints,
)
from fast_agent.llm.model_url_discovery import discover_model_url_catalog

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.cli.runtime.run_request import AgentRunRequest

PROFILE_ID = "qwen/qwen4-35b-a3b"


def _mock_httpx_transport(routes: dict[str, tuple[int, Any]]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in routes:
            status, payload = routes[path]
            return httpx.Response(status, json=payload)
        return httpx.Response(404, json={"error": "not found"})

    return httpx.MockTransport(_handler)


def test_root_cli_routes_model_profile_to_go(monkeypatch: pytest.MonkeyPatch) -> None:
    assert "--model-profile" in GO_SPECIFIC_OPTIONS
    assert "--model-profile" in LONG_OPTIONS_WITH_VALUES

    captured_argv: list[str] = []

    def fake_app() -> None:
        captured_argv.extend(sys.argv)

    monkeypatch.setattr(cli_main, "app", fake_app)
    monkeypatch.setattr(
        sys,
        "argv",
        ["fast-agent", "--model", "generic./tmp/ckpt", "--model-profile", PROFILE_ID],
    )

    cli_main.main()

    assert captured_argv[1] == "go"
    assert "--model" in captured_argv
    assert "--model-profile" in captured_argv
    assert PROFILE_ID in captured_argv


@pytest.mark.parametrize(
    ("raw_model", "expected_model"),
    [
        ("generic./tmp/ckpt", f"generic./tmp/ckpt?profile={PROFILE_ID}"),
        ("generic./tmp/ckpt?ptc=on", f"generic./tmp/ckpt?ptc=on&profile={PROFILE_ID}"),
    ],
)
def test_go_folds_model_profile_into_model_spec(
    monkeypatch: pytest.MonkeyPatch,
    raw_model: str,
    expected_model: str,
) -> None:
    captured: list[AgentRunRequest] = []
    monkeypatch.setattr(go_command, "run_request", lambda req: captured.append(req))
    monkeypatch.setattr(go_command, "_maybe_offer_recommended_plugins", lambda *_a, **_kw: None)
    monkeypatch.setattr(go_command, "_resolve_request_update_notice", lambda **_kw: None)

    result = CliRunner().invoke(
        go_command.app,
        ["--model", raw_model, "--model-profile", PROFILE_ID, "--no-home"],
    )

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert captured[0].model == expected_model


def test_go_model_url_omitting_model_folds_profile_and_prints_banner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = _mock_httpx_transport(
        {
            "/v1/models": (
                200,
                {
                    "data": [
                        {
                            "id": "/tmp/my-custom-lora",
                            "owned_by": "vllm",
                            "root": "/tmp/my-custom-lora",
                            "max_model_len": 131072,
                        }
                    ]
                },
            ),
            "/version": (200, {"version": "0.11.2"}),
        }
    )

    real_discover = discover_model_url_catalog

    async def _discover_with_mock(
        url: str,
        *,
        model_auth: str | None = None,
        api_key_env: str | None = None,
        config: object | None = None,
    ):
        return await real_discover(
            url,
            model_auth=model_auth,
            api_key_env=api_key_env,
            config=config,
            transport=transport,
        )

    monkeypatch.setattr(
        "fast_agent.llm.model_url_discovery.discover_model_url_catalog",
        _discover_with_mock,
    )

    captured: list[AgentRunRequest] = []
    monkeypatch.setattr(go_command, "run_request", lambda req: captured.append(req))
    monkeypatch.setattr(go_command, "_maybe_offer_recommended_plugins", lambda *_a, **_kw: None)
    monkeypatch.setattr(go_command, "_resolve_request_update_notice", lambda **_kw: None)

    result = CliRunner().invoke(
        go_command.app,
        [
            "--model-url",
            "http://localhost:8000/v1",
            "--model-profile",
            PROFILE_ID,
            "--no-home",
        ],
    )

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert captured[0].model is not None
    assert captured[0].model.endswith(f"?profile={PROFILE_ID}")
    assert f"profile: {PROFILE_ID}" in result.output


def _patch_local_llamacpp_discovery(
    monkeypatch: pytest.MonkeyPatch, *, with_multiple_tty_models: bool = False
) -> None:
    listing = LlamaCppModelListing(
        model_id="my-local-lora.gguf",
        owned_by="llamacpp",
        training_context_window=131072,
        status="loaded",
    )
    endpoints = LlamaCppServerEndpoints(
        requested_url="http://127.0.0.1:8080",
        server_url="http://127.0.0.1:8080",
        request_base_url="http://127.0.0.1:8080/v1",
    )
    models = (listing,)
    if with_multiple_tty_models:
        models = (listing, replace(listing, model_id="other.gguf"))
    catalog = LlamaCppDiscoveryCatalog(
        endpoints=endpoints,
        models=models,
        models_url="http://127.0.0.1:8080/v1/models",
        router_mode=False,
    )
    discovered = LlamaCppDiscoveredModel(
        listing=listing,
        props_url="http://127.0.0.1:8080/props",
        runtime_context_window=65536,
        max_output_tokens=None,
        temperature=None,
        top_k=None,
        top_p=None,
        min_p=None,
        tokenizes=("text/plain",),
        model_alias=None,
        matched_database_model=None,
    )

    async def _fake_discover(*, url: str | None = None):
        if with_multiple_tty_models:
            monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
            monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
        return catalog

    async def _fake_interrogate(*, catalog, model_id: str, autoload=None):
        assert model_id == "my-local-lora.gguf"
        return discovered

    monkeypatch.setattr(
        "fast_agent.llm.llamacpp_discovery.discover_local_llamacpp_catalog",
        _fake_discover,
    )
    monkeypatch.setattr(
        "fast_agent.llm.llamacpp_discovery.interrogate_llamacpp_model",
        _fake_interrogate,
    )


@pytest.mark.parametrize("prompt_args", [["-m", "hello"], ["-p", "prompt.md"]])
def test_local_one_shot_does_not_open_model_picker_on_tty(
    monkeypatch: pytest.MonkeyPatch, prompt_args: list[str]
) -> None:
    _patch_local_llamacpp_discovery(monkeypatch, with_multiple_tty_models=True)
    captured: list[AgentRunRequest] = []
    monkeypatch.setattr(go_command, "run_request", captured.append)

    async def fail_picker(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("An unattended request must not open a model picker")

    monkeypatch.setattr(
        "fast_agent.ui.llamacpp_model_picker.run_llamacpp_model_picker_async", fail_picker
    )

    result = CliRunner().invoke(go_command.local_app, ["--no-home", *prompt_args])

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert not captured[0].is_repl
    assert result.stdout == ""
    assert result.stderr == ""


@pytest.mark.parametrize("command", [["local"], ["go", "--local"]])
def test_local_bare_model_uses_only_local_picker(
    monkeypatch: pytest.MonkeyPatch, command: list[str]
) -> None:
    from fast_agent.ui.llamacpp_model_picker import LlamaCppModelPickerResult

    _patch_local_llamacpp_discovery(monkeypatch, with_multiple_tty_models=True)
    captured: list[AgentRunRequest] = []
    monkeypatch.setattr(go_command, "run_request", captured.append)
    choices = []

    async def pick(models, **kwargs):
        choices.append([model.model_id for model in models])
        return LlamaCppModelPickerResult(action="start_now", model_id="my-local-lora.gguf")

    monkeypatch.setattr("fast_agent.ui.llamacpp_model_picker.run_llamacpp_model_picker_async", pick)
    result = CliRunner().invoke(cli_main.app, [*command, "--model", "--no-home"])
    assert result.exit_code == 0, result.output
    assert choices == [["my-local-lora.gguf", "other.gguf"]]
    assert captured[0].model == "llamacpp-my-local-lora-gguf"
    assert not captured[0].force_model_picker


def test_go_local_forwards_query_params_and_folds_model_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_local_llamacpp_discovery(monkeypatch)
    captured: list[AgentRunRequest] = []
    monkeypatch.setattr(go_command, "run_request", lambda req: captured.append(req))
    monkeypatch.setattr(go_command, "_maybe_offer_recommended_plugins", lambda *_a, **_kw: None)
    monkeypatch.setattr(go_command, "_resolve_request_update_notice", lambda **_kw: None)

    # 1. --local with inline query on --model
    result_query = CliRunner().invoke(
        go_command.app,
        ["--local", "--model", "my-local-lora.gguf?ptc=on&reasoning=high", "--no-home"],
    )
    assert result_query.exit_code == 0, result_query.output
    assert len(captured) == 1
    assert captured[0].model is not None
    assert captured[0].model.endswith("?ptc=on&reasoning=high")

    # 2. --local omitting --model with --model-profile
    captured.clear()
    result_profile = CliRunner().invoke(
        go_command.app,
        ["--local", "--model-profile", PROFILE_ID, "--no-home"],
    )
    assert result_profile.exit_code == 0, result_profile.output
    assert len(captured) == 1
    assert captured[0].model is not None
    assert captured[0].model.endswith(f"?profile={PROFILE_ID}")
    assert f"profile: {PROFILE_ID}" in result_profile.output

    # 3. --local with both --model query and --model-profile
    captured.clear()
    result_both = CliRunner().invoke(
        go_command.app,
        [
            "--local",
            "--model",
            "?ptc=on",
            "--model-profile",
            PROFILE_ID,
            "--no-home",
        ],
    )
    assert result_both.exit_code == 0, result_both.output
    assert len(captured) == 1
    assert captured[0].model is not None
    assert captured[0].model.endswith(f"?ptc=on&profile={PROFILE_ID}")


@pytest.mark.parametrize(
    ("args", "expected_error"),
    [
        (["--model", "generic./tmp/ckpt", "--model-profile", "   "], "Cannot be empty"),
        (
            ["--model", "generic./tmp/ckpt", "--model-profile", "nonexistent/model"],
            "Unknown model profile",
        ),
        (
            ["--model", "generic./tmp/ckpt", "--model-profile", f"{PROFILE_ID}?ptc=on"],
            "without query parameters",
        ),
        (
            ["--model", "generic./tmp/ckpt", "--model-profile", f"{PROFILE_ID}&ptc=on"],
            "without query parameters",
        ),
        (
            ["--model-profile", PROFILE_ID],
            "Requires --model, --model-url, or --local",
        ),
        (
            ["--model", "?ptc=on", "--model-profile", PROFILE_ID],
            "Requires --model, --model-url, or --local",
        ),
        (
            ["--models", "generic.a,generic.b", "--model-profile", PROFILE_ID],
            "multiple models",
        ),
        (
            ["--model", MODEL_PICKER_SENTINEL, "--model-profile", PROFILE_ID],
            "--model without a value",
        ),
        (
            ["--model", "generic./tmp/ckpt", "--resume", "sess-1", "--model-profile", PROFILE_ID],
            "--resume",
        ),
        (
            [
                "--model",
                f"generic./tmp/ckpt?profile={PROFILE_ID}",
                "--model-profile",
                PROFILE_ID,
            ],
            "inline ?profile=",
        ),
    ],
)
def test_go_model_profile_validation_errors(
    args: list[str],
    expected_error: str,
) -> None:
    result = CliRunner(env={"COLUMNS": "200"}).invoke(go_command.app, [*args, "--no-home"])
    assert result.exit_code != 0
    import re

    ansi_stripped = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    normalized_output = " ".join(ansi_stripped.replace("│", " ").split())
    assert expected_error in normalized_output


def test_program_resume_replay_args_strips_model_profile() -> None:
    assert _replay_args(
        ["go", "--model", "generic./tmp/ckpt", "--model-profile", PROFILE_ID, "--shell"]
    ) == ["go", "--shell"]
    assert _replay_args(["--model=generic./tmp/ckpt", f"--model-profile={PROFILE_ID}", "-x"]) == [
        "go",
        "-x",
    ]


def test_check_models_for_model_with_model_profile_json() -> None:
    result = CliRunner(env={"COLUMNS": "200"}).invoke(
        check_command.app,
        [
            "models",
            "--for-model",
            "generic./tmp/ckpt",
            "--model-profile",
            PROFILE_ID,
            "--json",
        ],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["models"] == [f"generic./tmp/ckpt?profile={PROFILE_ID}"]


def test_serve_and_serve_a2a_fold_model_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[AgentRunRequest] = []
    monkeypatch.setattr(serve_command, "run_request", lambda req: captured.append(req))

    result_serve = CliRunner().invoke(
        serve_command.app,
        ["--model", "generic./tmp/ckpt", "--model-profile", PROFILE_ID, "--no-home"],
    )
    assert result_serve.exit_code == 0, result_serve.output
    assert captured[-1].model == f"generic./tmp/ckpt?profile={PROFILE_ID}"

    result_a2a = CliRunner().invoke(
        serve_command.app,
        ["a2a", "--model", "generic./tmp/ckpt", "--model-profile", PROFILE_ID, "--no-home"],
    )
    assert result_a2a.exit_code == 0, result_a2a.output
    assert captured[-1].model == f"generic./tmp/ckpt?profile={PROFILE_ID}"


def test_acp_folds_model_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[AgentRunRequest] = []
    monkeypatch.setattr(acp_command, "run_request", lambda req: captured.append(req))

    result = CliRunner().invoke(
        acp_command.app,
        ["--model", "generic./tmp/ckpt", "--model-profile", PROFILE_ID, "--no-home"],
    )
    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert captured[0].model == f"generic./tmp/ckpt?profile={PROFILE_ID}"


def test_batch_run_folds_model_profile_even_with_batch_resume(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    input_file = tmp_path / "in.jsonl"
    output_file = tmp_path / "out.jsonl"
    input_file.write_text('{"prompt": "hi"}\n', encoding="utf-8")

    captured_models: list[str | None] = []

    def fake_run_structured_batch_options(options: Any) -> dict[str, Any]:
        captured_models.append(options.model)
        return {"processed": 0}

    monkeypatch.setattr(
        batch_command,
        "_run_structured_batch_options",
        fake_run_structured_batch_options,
    )

    result = CliRunner().invoke(
        batch_command.app,
        [
            "run",
            "--input",
            str(input_file),
            "--output",
            str(output_file),
            "--prompt",
            "Answer",
            "--model",
            "generic./tmp/ckpt",
            "--model-profile",
            PROFILE_ID,
            "--resume",
        ],
    )
    assert result.exit_code == 0, result.output
    assert captured_models == [f"generic./tmp/ckpt?profile={PROFILE_ID}"]


def test_fastagent_constructor_folds_model_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["agent.py", "--model", "generic./tmp/ckpt", "--model-profile", PROFILE_ID],
    )
    app = FastAgent("test-app", parse_cli_args=True)
    assert app.args.model == f"generic./tmp/ckpt?profile={PROFILE_ID}"


def test_fastagent_constructor_rejects_model_profile_without_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["agent.py", "--model-profile", PROFILE_ID],
    )
    with pytest.raises(SystemExit) as exc_info:
        FastAgent("test-app", parse_cli_args=True)
    assert exc_info.value.code == 2
