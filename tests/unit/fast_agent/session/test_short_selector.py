"""The ordinary CLI can abbreviate journals without changing exact-ID APIs."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from fast_agent.session import (
    SessionManager,
    display_session_name,
    format_session_entries,
    format_session_reference,
)
from fast_agent.session.journal import catalog
from fast_agent.session.journal.migrate import import_session
from fast_agent.tools.codex_web_search import CodexWebSearchAdapter
from fast_agent.ui.prompt.completer import CompletionEngine
from tests.support.journal import scripted_agent
from tests.support.legacy_session import write_legacy_session

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fast_agent.acp.acp_context import ACPContext


@pytest.fixture
def manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[SessionManager]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    manager = SessionManager(cwd=tmp_path, home_override=tmp_path / ".fast-agent")
    try:
        yield manager
    finally:
        manager.close()


@pytest.mark.asyncio
async def test_imported_label_completes_and_resumes_the_original_transcript(
    manager: SessionManager,
) -> None:
    home, workspace = manager.home_dir, manager.workspace_dir
    source_id = "cafe1234" + "0" * 24
    write_legacy_session(home, workspace, source_id)
    assert manager.resolve_session_name("jcafe1234") != source_id
    async with scripted_agent(name="agent", enabled=False) as (agent, llm):
        imported = await import_session(home, source_id, workspace=workspace)
        label = f"j{imported[:6]}"
        [stored] = manager.list_sessions()
        assert label in format_session_reference(stored)
        for mode in ("compact", "verbose"):
            [line, *_] = format_session_entries([stored], None, mode=mode)
            assert label in line and imported not in line

        engine = CompletionEngine(agents=[agent.name], session_manager=manager)
        [choice] = engine.complete(f"/resume {label.upper()}")
        assert choice.display_text == label
        assert choice.text == imported

        agent.load_message_history([])
        result = await manager.resume_session_agents_async({agent.name: agent}, label.upper())
        assert result is not None and result.session.session_id == imported
        assert [msg.first_text() for msg in agent.message_history] == [
            "imported message",
            "imported message",
        ]
        assert not llm.calls


@pytest.mark.asyncio
async def test_ambiguous_or_invalid_selector_never_resumes_latest(manager: SessionManager) -> None:
    first = "abcd1234" + "a" * 24
    second = "abcd1234" + "b" * 24
    manager.create_session_with_id(first, metadata={"title": "visible"})
    manager.create_session_with_id(second)
    for selector in ("jabcd1234", "ABCD1234", "jabc", "abcd123", "jabcdefg0", "../jabcd1234"):
        assert await manager.resume_session_agents_async({}, selector) is None
        assert manager.fork_session(selector) is None
        assert not manager.delete_session(selector)
    assert manager.resolve_session_name(first[:9].upper()) == first
    assert manager.resolve_session_name(second[:31]) == second
    assert manager.resolve_session_name(first) == first
    sessions = manager.list_sessions()
    assert {s.session_id for s in sessions} == {first, second}
    listing = "\n".join(format_session_entries(sessions, None, mode="compact"))
    assert first in listing and second in listing


def test_short_collision_allows_older_eight_digit_labels(manager: SessionManager) -> None:
    first = "abcd1234" + "a" * 24
    second = "abcd1256" + "b" * 24
    manager.create_session_with_id(first)
    manager.create_session_with_id(second)
    assert manager.resolve_session_name("jabcd12") == "jabcd12"
    assert manager.resolve_session_name("jabcd1234") == first
    assert manager.resolve_session_name("jabcd1256") == second
    listing = "\n".join(format_session_entries(manager.list_sessions(), None, mode="compact"))
    assert first in listing and second in listing


def test_migrated_numeric_label_is_not_displayed_as_an_ordinal() -> None:
    assert display_session_name("2701011010-000001") == "2701011010-000001"


def test_exact_names_win_and_ordinary_selectors_do_not_change_exact_apis(
    manager: SessionManager,
) -> None:
    journal = manager.create_session_with_id("deadbeef" + "0" * 24)
    assert display_session_name(journal.session_id) == "jdeadbe"
    for selector in ("jdeadbe", "jdeadbeef", "deadbeef"):
        assert manager.resolve_session_name(selector) == journal.session_id
        assert manager.read_session(selector) is None
        assert manager.load_session(selector) is None
        assert not manager.delete_session(selector)
        with pytest.raises(ValueError):
            catalog.resolve(manager.home_dir, selector)
        manager.create_session_with_id(selector)
        assert manager.resolve_session_name(selector) == selector
    listing = format_session_entries(manager.list_sessions(), None, mode="verbose")
    assert any(journal.session_id in line for line in listing)


def test_dated_ids_share_the_selector_namespace_with_older_journals(
    manager: SessionManager,
) -> None:
    dated = manager.create_session_with_id("20270102-143200-j112233ddeeff0011")
    assert display_session_name(dated.session_id) == "j112233"
    for selector in ("j112233", "J112233DD", "112233dd"):
        assert manager.resolve_session_name(selector) == dated.session_id
    assert catalog.resolve(manager.home_dir, dated.session_id) == dated.session_id
    older = manager.create_session_with_id("112233ab000000000000000000000000")
    assert manager.resolve_session_name("j112233") == "j112233"
    assert manager.resolve_session_name("j112233ab") == older.session_id
    assert manager.resolve_session_name("j112233dd") == dated.session_id
    listing = format_session_entries(manager.list_sessions(), None, mode="verbose")
    for session in (older, dated):
        assert any(session.session_id in line for line in listing)


def test_unreadable_names_cannot_redirect_an_alias(manager: SessionManager) -> None:
    valid = manager.create_session_with_id("1234abcd" + "f" * 24)
    shadow = manager.create_session_with_id("j1234abcd")
    collision = manager.create_session_with_id("1234abcd" + "e" * 24)
    manager.close()
    for session in (shadow, collision):
        (session.directory / "session.json").write_text("{}")
    assert manager.resolve_session_name("j1234abcd") == "j1234abcd"
    assert manager.resolve_session_name("1234abcd") == "1234abcd"
    assert manager.resolve_session_name(valid.session_id[:9]) == valid.session_id


def test_prefix_cannot_select_a_foreign_workspace(manager: SessionManager) -> None:
    other = manager.workspace_dir / "other"
    other.mkdir()
    foreign = SessionManager(cwd=other, home_override=manager.home_dir)
    try:
        saved = foreign.create_session()
        label = display_session_name(saved.session_id)
        assert foreign.resolve_session_name(label) == saved.session_id
        assert manager.resolve_session_name(label) == label
    finally:
        foreign.close()


def test_numeric_prefix_is_explicit_not_an_ordinal(manager: SessionManager) -> None:
    journal = manager.create_session_with_id("00000001" + "f" * 24)
    other = manager.create_session_with_id("other", metadata={"title": "newest"})
    assert display_session_name(journal.session_id) == "j000000"
    assert manager.resolve_session_name(" J000000 ") == journal.session_id
    assert manager.resolve_session_name(" J00000001 ") == journal.session_id
    assert manager.resolve_session_name("00000001") == other.session_id
    assert manager.resolve_session_name("00000001F") == journal.session_id
    assert manager.resolve_session_name("j00000001f") != journal.session_id


def test_custom_ids_are_not_prefix_targets(manager: SessionManager) -> None:
    for custom in ("cafe1234-custom", "cafe1234" + "A" * 24, "cafe1234" + "f" * 23):
        manager.create_session_with_id(custom)
        assert display_session_name(custom) == custom
        assert manager.resolve_session_name(custom) == custom
        assert manager.resolve_session_name("cafe1234") != custom
        assert manager.resolve_session_name("jcafe1234") != custom


def test_legacy_six_character_suffix_does_not_select_a_journal(manager: SessionManager) -> None:
    manager.create_session_with_id("abcdef12" + "0" * 24)
    assert manager.resolve_session_name("abcdef") == "abcdef"
    ordinary = manager.create_session_with_id("2701021234-abcdef")
    assert format_session_reference(ordinary) == "abcdef"
    assert manager.resolve_session_name("abcdef") == ordinary.session_id


@pytest.mark.asyncio
async def test_acp_metadata_cannot_target_a_short_selector(manager: SessionManager) -> None:
    journal = manager.create_session()
    label = display_session_name(journal.session_id)
    async with scripted_agent(enabled=False) as (agent, _):
        assert agent.context is not None
        agent.context.session_manager = manager
        agent.context.acp = cast("ACPContext", SimpleNamespace(session_id=label))
        search = CodexWebSearchAdapter(agent)
        identity = search.session_id()
        assert search.metadata_key not in journal.snapshot.metadata.extras

        exact = manager.create_session_with_id(label)
        assert search.session_id() == identity
        assert exact.snapshot.metadata.extras[search.metadata_key] == identity
