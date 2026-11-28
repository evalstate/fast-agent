from __future__ import annotations

import subprocess
from dataclasses import replace

import yaml

from fast_agent.cards import manager
from fast_agent.paths import resolve_home_paths


def test_format_card_pack_publish_status_normalizes_detail(tmp_path) -> None:
    text, style = manager.format_card_pack_publish_status(
        manager.CardPackPublishResult(
            pack_name="alpha",
            pack_dir=tmp_path / "alpha",
            status="publish_failed",
            detail="  push\n\nfailed  ",
        )
    )

    assert text == "publish failed: push failed"
    assert style == "yellow"


def test_format_card_pack_publish_status_ignores_blank_detail(tmp_path) -> None:
    text, style = manager.format_card_pack_publish_status(
        manager.CardPackPublishResult(
            pack_name="alpha",
            pack_dir=tmp_path / "alpha",
            status="publish_failed",
            detail="   ",
        )
    )

    assert text == "publish failed"
    assert style == "yellow"


def _git(repo, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _init_repo(repo) -> None:
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True, text=True)
    _git(repo, "config", "user.email", "tests@example.com")
    _git(repo, "config", "user.name", "Test User")


def _commit_all(repo, message: str) -> str:
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _write_pack(repo, *, body: str) -> None:
    pack_root = repo / "packs" / "alpha"
    (pack_root / "agent-cards").mkdir(parents=True, exist_ok=True)
    (pack_root / "agent-cards" / "alpha.md").write_text(
        "---\nname: alpha\nmodel: passthrough\n---\n\n" + body + "\n",
        encoding="utf-8",
    )
    (pack_root / "card-pack.yaml").write_text(
        "schema_version: 1\n"
        "name: alpha\n"
        "kind: card\n"
        "install:\n"
        "  agent_cards: ['agent-cards/alpha.md']\n"
        "  files: []\n"
        "  tool_cards: []\n",
        encoding="utf-8",
    )


def _pack(repo) -> manager.MarketplaceCardPack:
    return manager.MarketplaceCardPack(
        name="alpha",
        description="test",
        kind="card",
        repo_url=str(repo),
        repo_ref=None,
        repo_path="packs/alpha",
        source_url=None,
    )


def test_install_from_manifest_path_tracks_whole_card_pack_directory(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _write_pack(repo, body="v1")
    _commit_all(repo, "initial")

    home_paths = resolve_home_paths(override=tmp_path / ".fast-agent", cwd=tmp_path)
    manager._install_marketplace_card_pack_sync(
        manager.MarketplaceCardPack(
            name="alpha",
            description="test",
            kind="card",
            repo_url=str(repo),
            repo_ref=None,
            repo_path="packs/alpha/card-pack.yaml",
            source_url=None,
        ),
        home_paths,
        False,
        False,
        None,
    )

    source, error = manager.read_installed_card_pack_source(home_paths.card_packs / "alpha")
    assert error is None
    assert source is not None
    assert source.repo_path == "packs/alpha"
    assert source.installed_path_oid is not None

    _write_pack(repo, body="v2")
    _commit_all(repo, "update card")

    updates = manager.check_card_pack_updates(home_paths=home_paths)

    assert len(updates) == 1
    assert updates[0].status == "update_available"


def test_update_check_and_apply(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _write_pack(repo, body="v1")
    _commit_all(repo, "initial")

    home_paths = resolve_home_paths(override=tmp_path / ".fast-agent", cwd=tmp_path)
    manager._install_marketplace_card_pack_sync(_pack(repo), home_paths, False, False, None)

    _write_pack(repo, body="v2")
    second_commit = _commit_all(repo, "update")

    updates = manager.check_card_pack_updates(home_paths=home_paths)
    assert len(updates) == 1
    assert updates[0].status == "update_available"

    applied = manager.apply_card_pack_updates(updates, home_paths=home_paths, force=False)
    assert len(applied) == 1
    assert applied[0].status == "updated"

    installed_card = home_paths.agent_cards / "alpha.md"
    assert "v2" in installed_card.read_text(encoding="utf-8")

    source, error = manager.read_installed_card_pack_source(home_paths.card_packs / "alpha")
    assert error is None
    assert source is not None
    assert source.installed_commit == second_commit


def test_update_skips_dirty_without_force_and_overwrites_with_force(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _write_pack(repo, body="v1")
    _commit_all(repo, "initial")

    home_paths = resolve_home_paths(override=tmp_path / ".fast-agent", cwd=tmp_path)
    manager._install_marketplace_card_pack_sync(_pack(repo), home_paths, False, False, None)

    _write_pack(repo, body="v2")
    _commit_all(repo, "update")

    installed_card = home_paths.agent_cards / "alpha.md"
    installed_card.write_text(
        installed_card.read_text(encoding="utf-8") + "\nlocal edit\n",
        encoding="utf-8",
    )

    updates = manager.check_card_pack_updates(home_paths=home_paths)
    assert updates[0].status == "update_available"

    skipped = manager.apply_card_pack_updates(
        [updates[0]],
        home_paths=home_paths,
        force=False,
    )
    assert skipped[0].status == "skipped_dirty"
    assert "local edit" in installed_card.read_text(encoding="utf-8")

    forced = manager.apply_card_pack_updates(
        [updates[0]],
        home_paths=home_paths,
        force=True,
    )
    assert forced[0].status == "updated"
    installed_text = installed_card.read_text(encoding="utf-8")
    assert "v2" in installed_text
    assert "local edit" not in installed_text


def test_update_reports_invalid_pack_when_manifest_path_is_directory(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _write_pack(repo, body="v1")
    _commit_all(repo, "initial")

    home_paths = resolve_home_paths(override=tmp_path / ".fast-agent", cwd=tmp_path)
    manager._install_marketplace_card_pack_sync(_pack(repo), home_paths, False, False, None)

    manifest_path = home_paths.card_packs / "alpha" / "card-pack.yaml"
    manifest_path.unlink()
    manifest_path.mkdir()

    updates = manager.check_card_pack_updates(home_paths=home_paths)

    assert updates[0].status == "invalid_local_pack"
    assert updates[0].detail == "card-pack.yaml not found"


def test_force_update_preserves_existing_last_used_model_in_pack_config(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)

    pack_root = repo / "packs" / "alpha"
    pack_root.mkdir(parents=True, exist_ok=True)
    (pack_root / "fastagent.config.yaml").write_text(
        'default_model: "$system.default"\n'
        "model_references:\n"
        "  system:\n"
        "    fast: codexspark\n"
        "    last_used: codexplan\n",
        encoding="utf-8",
    )
    (pack_root / "card-pack.yaml").write_text(
        "schema_version: 1\n"
        "name: alpha\n"
        "kind: card\n"
        "install:\n"
        "  agent_cards: []\n"
        "  files:\n"
        "    - 'fastagent.config.yaml'\n"
        "  tool_cards: []\n",
        encoding="utf-8",
    )
    _commit_all(repo, "initial")

    home_paths = resolve_home_paths(override=tmp_path / ".fast-agent", cwd=tmp_path)
    manager._install_marketplace_card_pack_sync(_pack(repo), home_paths, False, False, None)

    config_path = home_paths.root / "fast-agent.yaml"
    config_path.write_text(
        'default_model: "$system.default"\n'
        "model_references:\n"
        "  system:\n"
        "    fast: codexspark\n"
        "    last_used: gpt-4.1-mini\n",
        encoding="utf-8",
    )

    (pack_root / "fastagent.config.yaml").write_text(
        'default_model: "$system.default"\n'
        "model_references:\n"
        "  system:\n"
        "    fast: codexmax\n"
        "    last_used: codexmax\n"
        "mcp:\n"
        "  targets:\n"
        "    - name: openai\n"
        "      target: https://developers.openai.com/mcp\n",
        encoding="utf-8",
    )
    _commit_all(repo, "update")

    updates = manager.check_card_pack_updates(home_paths=home_paths)
    assert updates[0].status == "update_available"

    applied = manager.apply_card_pack_updates(
        [updates[0]],
        home_paths=home_paths,
        force=True,
    )
    assert applied[0].status == "updated"

    with open(config_path, "r", encoding="utf-8") as handle:
        saved = yaml.safe_load(handle)

    assert saved["model_references"]["system"]["fast"] == "codexmax"
    assert saved["model_references"]["system"]["last_used"] == "gpt-4.1-mini"
    assert saved["mcp"]["targets"][0]["name"] == "openai"


def test_publish_commits_local_changes_without_push(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _write_pack(repo, body="v1")
    _commit_all(repo, "initial")

    home_paths = resolve_home_paths(override=tmp_path / ".fast-agent", cwd=tmp_path)
    install_result = manager._install_marketplace_card_pack_sync(
        _pack(repo), home_paths, False, False, None
    )

    installed_card = home_paths.agent_cards / "alpha.md"
    installed_card.write_text(
        installed_card.read_text(encoding="utf-8") + "\nlocal publish edit\n",
        encoding="utf-8",
    )

    publish_result = manager.publish_local_card_pack(
        install_result.pack_dir,
        home_paths=home_paths,
        push=False,
        commit_message="publish alpha",
    )

    assert publish_result.status == "committed"
    assert publish_result.commit is not None
    source, error = manager.read_installed_card_pack_source(install_result.pack_dir)
    assert error is None
    assert source is not None
    assert source.installed_commit == publish_result.commit

    repo_card = repo / "packs" / "alpha" / "agent-cards" / "alpha.md"
    repo_text = repo_card.read_text(encoding="utf-8")
    assert "local publish edit" in repo_text


def test_publish_creates_patch_when_push_fails(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _write_pack(repo, body="v1")
    _commit_all(repo, "initial")

    home_paths = resolve_home_paths(override=tmp_path / ".fast-agent", cwd=tmp_path)
    install_result = manager._install_marketplace_card_pack_sync(
        _pack(repo), home_paths, False, False, None
    )

    installed_card = home_paths.agent_cards / "alpha.md"
    installed_card.write_text(
        installed_card.read_text(encoding="utf-8") + "\nchange for push failure\n",
        encoding="utf-8",
    )

    publish_result = manager.publish_local_card_pack(
        install_result.pack_dir,
        home_paths=home_paths,
        push=True,
    )

    assert publish_result.status == "publish_failed"
    assert publish_result.commit is not None
    assert publish_result.patch_path is not None
    assert publish_result.patch_path.exists()

    source, error = manager.read_installed_card_pack_source(install_result.pack_dir)
    assert error is None
    assert source is not None
    assert source.installed_commit == publish_result.commit


def test_publish_remote_clone_failure_can_retain_temp_checkout(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _write_pack(repo, body="v1")
    _commit_all(repo, "initial")

    home_paths = resolve_home_paths(override=tmp_path / ".fast-agent", cwd=tmp_path)
    install_result = manager._install_marketplace_card_pack_sync(
        _pack(repo), home_paths, False, False, None
    )

    source, error = manager.read_installed_card_pack_source(install_result.pack_dir)
    assert error is None
    assert source is not None

    manager.write_installed_card_pack_source(
        install_result.pack_dir,
        replace(source, repo_url="foo://example.invalid/card-packs.git"),
    )

    temp_root = tmp_path / "publish-temp"
    publish_result = manager.publish_local_card_pack(
        install_result.pack_dir,
        home_paths=home_paths,
        push=False,
        keep_temp=True,
        temp_dir=temp_root,
    )

    assert publish_result.status == "source_unreachable"
    assert publish_result.retained_temp_dir is not None
    assert publish_result.retained_temp_dir.exists()
    assert publish_result.retained_temp_dir.parent == temp_root


def test_card_pack_pinned_local_ref_ignores_dirty_worktree_during_update_check(tmp_path) -> None:
    repo = tmp_path / "repo"
    _init_repo(repo)
    _write_pack(repo, body="v1")
    commit = _commit_all(repo, "initial")
    branch = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")

    pinned_home = resolve_home_paths(override=tmp_path / ".fast-agent-pinned", cwd=tmp_path)
    pinned_pack = replace(_pack(repo), repo_ref=branch)
    manager._install_marketplace_card_pack_sync(pinned_pack, pinned_home, False, False, None)

    unpinned_home = resolve_home_paths(override=tmp_path / ".fast-agent-unpinned", cwd=tmp_path)
    manager._install_marketplace_card_pack_sync(_pack(repo), unpinned_home, False, False, None)

    (repo / "packs" / "alpha" / "card-pack.yaml").unlink()

    pinned_updates = manager.check_card_pack_updates(home_paths=pinned_home)
    assert len(pinned_updates) == 1
    assert pinned_updates[0].status == "up_to_date"
    assert pinned_updates[0].current_revision == commit
    assert pinned_updates[0].available_revision == commit

    unpinned_updates = manager.check_card_pack_updates(home_paths=unpinned_home)
    assert len(unpinned_updates) == 1
    assert unpinned_updates[0].status == "source_path_missing"
