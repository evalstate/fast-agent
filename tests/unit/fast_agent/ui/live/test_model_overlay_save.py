from __future__ import annotations

import os
from pathlib import Path

import pytest

from fast_agent.constants import FAST_AGENT_RUNTIME_HOME
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    ModelOverlayConnection,
    ModelOverlayManifest,
    ModelOverlayMetadata,
    load_model_overlay_registry,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_overlay_save import ModelOverlaySave
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, layout_frame


@pytest.fixture
def isolated_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    home = tmp_path / ".fast-agent"
    monkeypatch.setenv("FAST_AGENT_HOME", str(home))
    monkeypatch.delenv(FAST_AGENT_RUNTIME_HOME, raising=False)
    return home


def _alias(sheet: ModelOverlaySave, value: str) -> None:
    sheet.handle(KeyEvent("end"))
    sheet.handle(KeyEvent("ctrl_u"))
    sheet.handle(PasteEvent(value))


def _confirm(sheet: ModelOverlaySave) -> str:
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.done and step.result is not None, sheet.frame().status
    return step.result


def _discovered(
    connection: ModelOverlayConnection,
    *,
    override_api_key: str | None = None,
) -> LoadedModelOverlay:
    return LoadedModelOverlay(
        ModelOverlayManifest(
            name="session-llama",
            provider=Provider.GENERIC,
            model="test-lab/Llama",
            connection=connection,
            metadata=ModelOverlayMetadata(context_window=32768, max_output_tokens=16384),
        ),
        manifest_path=Path("<model-url>"),
        override_api_key=override_api_key,
        preserve_wire_model_name=True,
        isolate_origin_headers=True,
    )


def test_saving_requires_confirmation_and_preserves_tuning(isolated_home: Path) -> None:
    spec = "sol?reasoning=xhigh&context_window=64k&compact_at=0.75&temp=0.15"
    sheet = ModelOverlaySave(spec)
    frame = sheet.frame()
    rendered = "\n".join(text.plain for text, _ in layout_frame(frame, cols=80, max_rows=18))
    assert "Save as…" in rendered
    preview = [
        line
        for line in rendered.splitlines()
        if line.strip().startswith(("Route:", "Auth:", "Context:", "Defaults:"))
    ]
    assert len(preview) == 4
    assert len({len(line) - len(line.partition(":")[2].lstrip()) for line in preview}) == 1
    assert "reasoning=xhigh" in rendered
    assert "compact_at=0.75" in rendered
    assert not isolated_home.exists()

    _alias(sheet, "review-tune")
    saved = _confirm(sheet)
    assert saved == "review-tune"
    overlay = load_model_overlay_registry(home=isolated_home).by_name()["review-tune"]
    assert overlay.manifest.defaults.reasoning == "xhigh"
    assert overlay.manifest.defaults.temperature == 0.15
    assert overlay.manifest.defaults.context_window == 64000
    before, after = (ModelFactory.resolve_model_spec(item) for item in (spec, saved))
    assert after.provider == before.provider
    assert after.wire_model_name == before.wire_model_name
    assert after.model_config == before.model_config
    assert after.context_window == 64_000
    point = after.model_config.compact_at
    assert point and point.trigger_tokens(after.context_window) == 48_000

    # A saved copy with different overrides leaves the first model unchanged.
    copy = ModelOverlaySave(f"{saved}?context_window=128k&compact_at=0.6")
    _alias(copy, "review-wide")
    wide = ModelFactory.resolve_model_spec(_confirm(copy))
    assert wide.context_window == 128_000
    point = wide.model_config.compact_at
    assert point and point.trigger_tokens(wide.context_window) == 76_800
    assert ModelFactory.resolve_model_spec(saved).model_config == before.model_config


def test_escape_never_creates_files(isolated_home: Path) -> None:
    sheet = ModelOverlaySave("sol?reasoning=xhigh")
    step = sheet.handle(KeyEvent("escape"))
    assert step and step.done and step.result is None
    assert not isolated_home.exists()


def test_saves_discovered_overlay_with_environment_reference(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MODEL_TEST_TOKEN", "a-fake-credential")
    connection = ModelOverlayConnection(
        base_url="https://example.test/v1", auth="env", api_key_env="MODEL_TEST_TOKEN"
    )
    overlay = _discovered(connection)
    sheet = ModelOverlaySave(
        "session-llama?reasoning=high&profile=openai/gpt-oss-120b&compact_at=0.7", overlay=overlay
    )
    _alias(sheet, "llama-lab")
    saved = _confirm(sheet)
    assert saved == "llama-lab"
    text = (isolated_home / "model-overlays" / "llama-lab.yaml").read_text()
    assert "a-fake-credential" not in text
    persisted = load_model_overlay_registry(home=isolated_home).by_name()["llama-lab"]
    assert persisted.isolate_origin_headers
    assert persisted.manifest.connection == connection.model_copy(
        update={"isolate_origin_headers": True}
    )
    assert persisted.manifest.profile == "openai/gpt-oss-120b"
    assert persisted.manifest.metadata.context_window == 32768
    assert persisted.manifest.defaults.reasoning == "high"
    assert ModelFactory.resolve_model_spec(saved).wire_model_name == overlay.model_name
    assert overlay.name == "session-llama"


@pytest.mark.parametrize(
    ("connection", "override_api_key"),
    [
        (ModelOverlayConnection(base_url="http://localhost:8000/v1"), "test-credential"),
        (ModelOverlayConnection(base_url="http://localhost:8000/v1"), None),
        (
            ModelOverlayConnection(
                base_url="http://localhost:8000/v1",
                auth="none",
                default_headers={"x-test-auth": "test-credential"},
            ),
            None,
        ),
        (
            ModelOverlayConnection(
                base_url="http://name:test-credential@localhost:8000/v1", auth="none"
            ),
            None,
        ),
        (
            ModelOverlayConnection(
                base_url="http://localhost:8000/v1?api_key=test-credential", auth="none"
            ),
            None,
        ),
    ],
)
def test_rejects_unsafe_or_ambiguous_auth_without_echoing_secrets(
    isolated_home: Path, connection: ModelOverlayConnection, override_api_key: str | None
) -> None:
    sheet = ModelOverlaySave(
        "session-llama", overlay=_discovered(connection, override_api_key=override_api_key)
    )
    frame = sheet.frame()
    assert frame.status_kind == "error"
    assert frame.detail is None
    assert "test-credential" not in repr(frame)
    assert sheet.handle(KeyEvent("enter")) is None
    assert not isolated_home.exists()


def test_ambiguous_query_is_not_reflected_in_the_preview(isolated_home: Path) -> None:
    sheet = ModelOverlaySave("sol?compact_at=test-credential&compact_at=0.7")
    assert sheet.frame().status_kind == "error"
    assert "test-credential" not in repr(sheet.frame())
    assert sheet.handle(KeyEvent("enter")) is None
    assert not isolated_home.exists()


def test_validates_alias_against_builtins_and_fresh_registry(isolated_home: Path) -> None:
    sheet = ModelOverlaySave("sol?reasoning=xhigh")
    _alias(sheet, "../../test")
    result = sheet.handle(KeyEvent("enter"))
    assert result and not result.done and sheet.frame().status_kind == "error"
    assert not isolated_home.exists()

    for name in ("astra", "gpt-4o"):
        _alias(sheet, name)
        result = sheet.handle(KeyEvent("enter"))
        assert result and not result.done
        assert "already in use" in sheet.frame().status

    target = isolated_home / "model-overlays" / "different-filename.yml"
    target.parent.mkdir(parents=True)
    text = "name: Review-Tune\nprovider: generic\nmodel: a-test-route\n"
    target.write_text(text)
    _alias(sheet, "review-tune")
    result = sheet.handle(KeyEvent("enter"))
    assert result and not result.done
    assert "already in use" in sheet.frame().status
    assert target.read_text() == text
    assert list(target.parent.iterdir()) == [target]


def test_racing_writer_is_not_overwritten(
    isolated_home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sheet = ModelOverlaySave("sol?reasoning=xhigh")
    _alias(sheet, "review-tune")
    original_link = os.link

    def racing_link(src: Path, dst: Path) -> None:
        dst.write_text("another writer's manifest")
        original_link(src, dst)

    monkeypatch.setattr(os, "link", racing_link)
    step = sheet.handle(KeyEvent("enter"))
    assert step and not step.done
    assert "already in use" in sheet.frame().status
    output = isolated_home / "model-overlays" / "review-tune.yaml"
    assert output.read_text() == "another writer's manifest"
    assert list(output.parent.iterdir()) == [output]


@pytest.mark.parametrize("explicit_start", [False, True])
def test_uses_home_from_config_even_when_no_overlay_directory_exists(
    isolated_home: Path, tmp_path: Path, explicit_start: bool
) -> None:
    custom_home = tmp_path / "custom-home"
    custom_home.mkdir()
    config = custom_home / "fast-agent.yaml"
    config.write_text("home: custom-home\n")
    sheet = ModelOverlaySave(
        "sol?reasoning=xhigh",
        config_path=config,
        start_path=custom_home if explicit_start else None,
    )
    _alias(sheet, "review-tune")
    assert _confirm(sheet) == "review-tune"
    assert (custom_home / "model-overlays" / "review-tune.yaml").is_file()
    assert not isolated_home.exists()


def test_no_home_does_not_write(isolated_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent import config

    settings = config.Settings()
    settings._fast_agent_no_home = True
    monkeypatch.setattr(config, "_settings", settings)
    sheet = ModelOverlaySave("sol")
    assert "disabled" in sheet.frame().status
    sheet.handle(KeyEvent("enter"))
    assert not isolated_home.exists()
