"""Prompt image policies, scoped learning and explicit vLLM rejections."""

from dataclasses import replace
from pathlib import Path

import httpx2
import pytest
import yaml
from openai import APIStatusError, BadRequestError
from pydantic import ValidationError

from fast_agent.config import GenericSettings, HuggingFaceSettings, OpenResponsesSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    ModelOverlayConnection,
    ModelOverlayManifest,
    serialize_model_overlay_manifest,
)
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
from fast_agent.llm.provider.prompt_image_limits import (
    PromptImageLimits,
    PromptImagePolicy,
    rejected_image_limit,
)
from fast_agent.llm.provider_types import Provider

_URL = "https://inference.example/v1"
_MESSAGE = "At most 4 image(s) may be provided in one prompt."
_HINT = " Set `--limit-mm-per-prompt` to increase this limit."
_PARAM = " (parameter=image)"


def test_nested_env_and_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    assert HuggingFaceSettings().max_prompt_images == "auto"
    assert GenericSettings().max_prompt_images == "auto"
    assert OpenResponsesSettings().max_prompt_images == "auto"

    monkeypatch.setenv("HF__MAX_PROMPT_IMAGES", "4")
    monkeypatch.setenv("GENERIC__MAX_PROMPT_IMAGES", "auto")
    monkeypatch.setenv("OPENRESPONSES__MAX_PROMPT_IMAGES", "7")
    config = Settings()
    assert config.hf and config.hf.max_prompt_images == 4
    assert config.generic and config.generic.max_prompt_images == "auto"
    assert config.openresponses and config.openresponses.max_prompt_images == 7
    monkeypatch.setenv("HF__MAX_PROMPT_IMAGES", "null")
    config = Settings()
    assert config.hf and config.hf.max_prompt_images is None
    monkeypatch.setenv("HF__MAX_PROMPT_IMAGES", "4.0")
    with pytest.raises(ValidationError, match="max_prompt_images"):
        Settings()


@pytest.mark.parametrize("value", [True, False, 0, -1, 1.0, 1.5, "0", "4.0", "off", "", []])
def test_invalid_image_count(value: object) -> None:
    for cls in (
        HuggingFaceSettings,
        GenericSettings,
        OpenResponsesSettings,
        ModelOverlayConnection,
    ):
        with pytest.raises(ValidationError, match="max_prompt_images"):
            cls.model_validate({"max_prompt_images": value})


@pytest.mark.parametrize(
    ("connection", "run_url", "expected"),
    [
        ({}, None, PromptImagePolicy(5, False)),
        ({"base_url": _URL + "/"}, None, PromptImagePolicy(5, False)),
        ({"base_url": _URL + "/other"}, None, PromptImagePolicy(None, True)),
        ({"base_url": _URL + "/other", "max_prompt_images": 2}, None, PromptImagePolicy(2, False)),
        ({"max_prompt_images": None}, None, PromptImagePolicy(None, False)),
        ({"max_prompt_images": "auto"}, None, PromptImagePolicy(None, True)),
        ({"max_prompt_images": 2}, "https://another.example/v1", PromptImagePolicy(None, True)),
        (
            {"base_url": _URL + "/other", "max_prompt_images": 2},
            "https://another.example/v1",
            PromptImagePolicy(None, True),
        ),
        ({"base_url": _URL + "/other", "max_prompt_images": 2}, _URL, PromptImagePolicy(5, False)),
    ],
)
def test_overlay_policy_round_trip(
    tmp_path: Path, connection: dict[str, object], run_url: str | None, expected: PromptImagePolicy
) -> None:
    manifest = ModelOverlayManifest(
        name="vision-test",
        provider=Provider.GENERIC,
        model="vision",
        connection=ModelOverlayConnection.model_validate(connection),
    )
    serialized = serialize_model_overlay_manifest(manifest)
    overlay = LoadedModelOverlay(
        manifest=ModelOverlayManifest.model_validate(yaml.safe_load(serialized)),
        manifest_path=tmp_path / "vision.yaml",
    )
    config = Settings(generic=GenericSettings(base_url=_URL, max_prompt_images=5))
    llm = GenericLLM(
        context=Context(config=config),
        model="vision",
        resolved_model_spec=replace(
            ModelFactory.resolve_model_spec("generic.vision"), overlay=overlay
        ),
        base_url=run_url or overlay.manifest.connection.base_url,
        run_model_base_url=run_url,
    )
    assert PromptImageLimits().resolve(llm, "vision") == expected


@pytest.mark.parametrize("limit", [4, "auto", None])
def test_unsupported_overlay_rejects_image_policy(limit: object) -> None:
    with pytest.raises(ValidationError, match="connection.max_prompt_images"):
        ModelOverlayManifest(
            name="vision-test",
            provider=Provider.OPENAI,
            model="vision",
            connection=ModelOverlayConnection.model_validate({"max_prompt_images": limit}),
        )


def test_auto_learns_per_instance_endpoint_and_wire_model() -> None:
    config = Settings(openresponses=OpenResponsesSettings(base_url=_URL))
    llm = OpenResponsesLLM(context=Context(config=config), model="vision")
    limits = PromptImageLimits()
    assert limits.resolve(llm, "vision") == PromptImagePolicy(None, True)
    limits.remember(llm, "vision", 3)
    assert limits.resolve(llm, "vision") == PromptImagePolicy(3, True)
    assert PromptImageLimits().resolve(llm, "vision") == PromptImagePolicy(None, True)
    assert limits.resolve(llm, "other") == PromptImagePolicy(None, True)
    assert config.openresponses
    config.openresponses.base_url = _URL + "/other"
    assert limits.resolve(llm, "vision") == PromptImagePolicy(None, True)
    config.openresponses.base_url = _URL
    assert limits.resolve(llm, "vision") == PromptImagePolicy(3, True)
    config.openresponses.max_prompt_images = None
    assert limits.resolve(llm, "vision") == PromptImagePolicy(None, False)
    config.openresponses.max_prompt_images = 8
    assert limits.resolve(llm, "vision") == PromptImagePolicy(8, False)


def test_auto_adapts_to_a_lower_cap_and_ignores_late_larger_success() -> None:
    config = Settings(generic=GenericSettings(base_url=_URL))
    llm = GenericLLM(context=Context(config=config), model="vision")
    limits = PromptImageLimits()
    limits.remember(llm, "vision", 4)
    policy = limits.resolve(llm, "vision")
    assert policy.adaptive and policy.limit == 4
    error = _error({"message": "At most 2 image(s) may be provided in one prompt."})
    lower = rejected_image_limit(error, sent=policy.limit)
    assert lower == 2
    limits.remember(llm, "vision", lower)
    assert limits.resolve(llm, "vision") == PromptImagePolicy(2, True)
    limits.remember(llm, "vision", 4)
    assert limits.resolve(llm, "vision") == PromptImagePolicy(2, True)


def _error(
    body: object = None, *, status: int = 400, message: str = "Error code: 400"
) -> APIStatusError:
    request = httpx2.Request("POST", _URL + "/chat/completions")
    error_cls = BadRequestError if status == 400 else APIStatusError
    return error_cls(message, response=httpx2.Response(status, request=request), body=body)


@pytest.mark.parametrize("suffix", ["", _PARAM, _HINT, _HINT + _PARAM])
def test_explicit_vllm_count(suffix: str) -> None:
    message = _MESSAGE + suffix
    details = {"message": message, "code": 400, "param": "image"}
    for error in (
        _error(details),
        _error({"error": details}),
        _error(message),
        _error(message=f"Error code: 400 - {message}"),
    ):
        assert rejected_image_limit(error, sent=5) == 4
        assert rejected_image_limit(error, sent=4) is None
        assert rejected_image_limit(error, sent=2) is None


def test_reduced_message_without_parameter() -> None:
    error = _error(message="Error code: 400 - At most 12 image(s) may be provided in one prompt.")
    assert rejected_image_limit(error, sent=15) == 12


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("Error code: 400 - " + _MESSAGE),
        _error(_MESSAGE, status=413),
        _error(_MESSAGE, status=422),
        _error(_MESSAGE, status=500),
        _error({"message": _MESSAGE, "param": "audio"}),
        _error({"error": {"message": _MESSAGE, "param": "messages"}}),
        _error({"param": "input", "error": {"message": _MESSAGE}}),
        _error({"error": {"message": _MESSAGE, "code": "context_length_exceeded"}}),
        _error({"type": "prompt_too_long", "message": _MESSAGE}),
        _error({"message": "invalid request", "metadata": {"message": _MESSAGE}}),
        _error({"message": "unrelated"}, message=_MESSAGE),
        _error({"message": [_MESSAGE]}),
        _error(_MESSAGE + " (parameter=audio)"),
        _error(_MESSAGE + " Extra text."),
        _error("Prompt included: " + _MESSAGE),
        _error(_MESSAGE.replace("image", "video")),
        _error(_MESSAGE.replace("4", "0")),
        _error(_MESSAGE.replace("4", "9" * 5000)),
        _error({"message": _MESSAGE, "parameter": "audio"}),
    ],
)
def test_unrelated_failure_is_not_an_image_limit(error: Exception) -> None:
    assert rejected_image_limit(error, sent=5) is None
