from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    ModelOverlayManifest,
    clear_ephemeral_model_overlays,
    register_ephemeral_model_overlay,
)
from fast_agent.ui.model_recents import load_recents, record_recent


def test_recents_are_bounded_and_update_tuning_per_selection(tmp_path: Path) -> None:
    for spec in ("astra", "sol?reasoning=medium", "opus", "sonnet", "haiku", "gemini"):
        record_recent(tmp_path, spec)

    assert load_recents(tmp_path) == ("gemini", "haiku", "sonnet", "opus", "sol?reasoning=medium")

    replacement = "sol?reasoning=high&context_window=256ki&compact_at=40%25&profile=gpt-6.2-sol"
    record_recent(tmp_path, replacement)
    assert load_recents(tmp_path) == (replacement, "gemini", "haiku", "sonnet", "opus")


def test_recents_stay_in_the_explicit_home_and_do_not_create_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    other_home = tmp_path / "other"
    other_home.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FAST_AGENT_HOME", str(other_home))

    record_recent(None, "astra")
    record_recent(tmp_path / "missing", "astra")
    assert load_recents(None) == ()
    assert list(tmp_path.iterdir()) == [other_home]
    assert not list(other_home.iterdir())

    record_recent(other_home, "astra")
    assert load_recents(other_home) == ("astra",)
    assert load_recents(tmp_path) == ()


def test_recent_file_contains_only_allowlisted_validated_settings(tmp_path: Path) -> None:
    record_recent(
        tmp_path,
        "responses.gpt-5.4?api_key=secret&temperature=0.4&"
        "reasoning=high&context_window=256ki&compact_at=bogus&profile=invalid%2Fcredential",
    )
    record_recent(tmp_path, "https://example.test/v1?token=hidden")
    record_recent(tmp_path, "openresponses.https://example.test/v1")
    record_recent(tmp_path, "openresponses.sk-unguessable-token")
    record_recent(tmp_path, "responses.gpt-5.4:sk-unguessable-token")
    record_recent(tmp_path, "sk-unguessable-token")

    path = tmp_path / "model-recents.json"
    assert json.loads(path.read_text()) == ["responses.gpt-5.4?reasoning=high&context_window=256ki"]
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_static_overlay_keeps_only_the_alias_and_ephemeral_shadow_is_ignored(
    tmp_path: Path,
) -> None:
    overlays = tmp_path / "model-overlays"
    overlays.mkdir()
    (overlays / "review.yaml").write_text(
        """
name: review
provider: openresponses
model: custom-private-id
connection:
  base_url: https://my-private-endpoint.test
  auth: env
  api_key_env: PRIVATE_KEY
""",
        encoding="utf-8",
    )
    record_recent(
        tmp_path,
        "review?profile=gpt-4.1&compact_at=128k&base_url=https://other.test&api_key=sensitive",
    )
    path = tmp_path / "model-recents.json"
    before = path.read_bytes()
    assert b"private" not in before
    assert b"sensitive" not in before
    assert load_recents(tmp_path) == ("review?compact_at=128k&profile=gpt-4.1",)

    ephemeral = LoadedModelOverlay(
        manifest=ModelOverlayManifest(name="review", provider="openresponses", model="mock"),
        manifest_path=Path("<model-url>"),
    )
    register_ephemeral_model_overlay(ephemeral)
    try:
        assert load_recents(tmp_path) == ()
        record_recent(tmp_path, "review")
        assert path.read_bytes() == before
    finally:
        clear_ephemeral_model_overlays()

    (overlays / "review.yaml").unlink()
    assert load_recents(tmp_path) == ()


@pytest.mark.parametrize("data", [b"not JSON", b"[" + b" " * 20000, b"\xff"])
def test_bad_history_does_not_block_new_record(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "model-recents.json"
    path.write_bytes(data)
    path.chmod(0o600)

    assert load_recents(tmp_path) == ()
    record_recent(tmp_path, "astra")
    assert load_recents(tmp_path) == ("astra",)


def test_symlink_history_is_neither_read_nor_written_through(tmp_path: Path) -> None:
    unrelated = tmp_path / "unrelated"
    unrelated.write_text('["sol"]', encoding="utf-8")
    unrelated.chmod(0o600)
    path = tmp_path / "model-recents.json"
    try:
        path.symlink_to(unrelated)
    except OSError:
        pytest.skip("Cannot create file symlinks on this system")

    assert load_recents(tmp_path) == ()
    record_recent(tmp_path, "astra")
    assert load_recents(tmp_path) == ("astra",)
    assert unrelated.read_text(encoding="utf-8") == '["sol"]'


def test_failed_replace_keeps_previous_history(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    record_recent(tmp_path, "astra")

    def fail_replace(_source: Path, _destination: Path) -> None:
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_replace)
    record_recent(tmp_path, "sol")

    assert load_recents(tmp_path) == ("astra",)
    assert [path.name for path in tmp_path.iterdir()] == ["model-recents.json"]
