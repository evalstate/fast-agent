from __future__ import annotations

import json
import subprocess
from functools import partial
from typing import TYPE_CHECKING

import pytest
import yaml
from typer.testing import CliRunner

from fast_agent.cli.commands import plugins as plugins_command
from fast_agent.cli.plugin_offer import offer_recommended_plugins
from fast_agent.cli.update_check import check_for_update_notice, fetch_marketplace_payload
from fast_agent.config import get_settings, update_global_settings
from fast_agent.marketplace.source_urls import resolve_tracking_marketplace_url
from fast_agent.marketplace.update_status import is_update_applicable
from fast_agent.plugins.marketplace import parse_marketplace_plugins
from fast_agent.plugins.models import InstalledPluginSource, MarketplacePlugin
from fast_agent.plugins.operations import (
    check_plugin_updates_in_roots,
    install_marketplace_plugin_sync,
)
from fast_agent.plugins.provenance import (
    read_installed_plugin_source,
    write_installed_plugin_source,
)
from fast_agent.plugins.updates import _is_downgrade, find_plugin_updates
from fast_agent.utils.versions import requirement_satisfied
from tests.support.git_fixtures import git_run as _git

if TYPE_CHECKING:
    from pathlib import Path

DAY = 24 * 3600


def _write_plugin(repo: Path, name: str, *, version: str = "0.1.0", reply: str = "ok") -> None:
    root = repo / "plugins" / name
    root.mkdir(parents=True, exist_ok=True)
    (root / "plugin.yaml").write_text(
        f"schema_version: 1\nname: {name}\nversion: {version}\ndescription: {name} plugin\n"
        f"commands:\n  {name}:\n    description: Run\n    handler: ./commands.py:run\n",
        encoding="utf-8",
    )
    (root / "commands.py").write_text(f"async def run(ctx):\n    return {reply!r}\n", "utf-8")


def _commit(repo: Path) -> None:
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "update")


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _git(repo, "config", "user.email", "tests@example.com")
    _git(repo, "config", "user.name", "Test User")
    for name in ("alpha", "beta", "gamma"):
        _write_plugin(repo, name)
    _commit(repo)
    return repo


def _publish(
    repo: Path,
    marketplace: Path,
    *,
    requires: str | None = None,
    bundle: tuple[str, ...] = ("alpha", "beta"),
) -> Path:
    """Write marketplace.json the way card-packs' sync script does."""
    entries = []
    for name in ("alpha", "beta", "gamma"):
        manifest = yaml.safe_load((repo / "plugins" / name / "plugin.yaml").read_text())
        entry = {
            "name": name,
            "description": f"{name} plugin",
            "repo_url": repo.as_posix(),
            "repo_path": f"plugins/{name}",
            "version": manifest["version"],
            "path_oid": _git(repo, "rev-parse", f"HEAD:plugins/{name}"),
        }
        if requires is not None:
            entry["requires_fast_agent"] = requires
        entries.append(entry)
    payload = {
        "command_plugins": entries,
        "plugin_bundles": [{"name": "recommended", "plugins": list(bundle)}],
    }
    marketplace.write_text(json.dumps(payload), encoding="utf-8")
    return marketplace


def test_marketplace_metadata_and_bundles_are_parsed(repo: Path, tmp_path: Path) -> None:
    marketplace = _publish(repo, tmp_path / "marketplace.json", requires=">=0.10.2")

    plugins = {p.name: p for p in parse_marketplace_plugins(json.loads(marketplace.read_text()))}

    assert plugins["alpha"].bundles == ("recommended",)
    assert plugins["gamma"].bundles == ()
    assert plugins["alpha"].version == "0.1.0"
    assert plugins["alpha"].path_oid == _git(repo, "rev-parse", "HEAD:plugins/alpha")
    assert plugins["alpha"].requires_fast_agent == ">=0.10.2"


def test_plugins_add_bundle_installs_missing_members_and_enables_all(
    repo: Path, tmp_path: Path
) -> None:
    marketplace = _publish(repo, tmp_path / "marketplace.json")
    home = tmp_path / ".fast-agent"
    config_path = tmp_path / "fast-agent.yaml"
    config_path.write_text(f"home: '{home.as_posix()}'\n", encoding="utf-8")
    (beta,) = [
        p
        for p in parse_marketplace_plugins(json.loads(marketplace.read_text()))
        if p.name == "beta"
    ]
    install_marketplace_plugin_sync(beta, destination_root=home / "plugins")

    old_settings = get_settings()
    get_settings(config_path=str(config_path))
    try:
        result = CliRunner().invoke(
            plugins_command.app,
            ["--registry", marketplace.as_posix(), "add", "--bundle", "recommended", "--project"],
            env={"COLUMNS": "200"},
        )
    finally:
        update_global_settings(old_settings)

    assert result.exit_code == 0, result.output
    assert "already installed" in result.output
    assert sorted(p.name for p in (home / "plugins").iterdir()) == ["alpha", "beta"]
    enabled = config_path.read_text(encoding="utf-8")
    assert "alpha" in enabled and "beta" in enabled and "gamma" not in enabled


def test_update_notice_agrees_with_plugins_update_and_respects_requirements(
    repo: Path, tmp_path: Path
) -> None:
    marketplace = _publish(repo, tmp_path / "marketplace.json")
    home = tmp_path / "home"
    root = home / "plugins"
    for plugin in parse_marketplace_plugins(
        json.loads(marketplace.read_text()), source_url=marketplace.as_posix()
    ):
        if plugin.name in ("alpha", "beta"):
            install_marketplace_plugin_sync(plugin, destination_root=root)
    check = partial(
        check_for_update_notice,
        home=home,
        current_version="0.10.5",
        fetch_latest_version=lambda: "0.10.5",
        interval_seconds=0,
        plugin_roots=[root],
    )
    assert check() is None

    # A change elsewhere in the repo does not count; a change to alpha does.
    (repo / "README.md").write_text("unrelated\n", encoding="utf-8")
    _write_plugin(repo, "alpha", version="0.2.0", reply="new")
    _commit(repo)
    _publish(repo, marketplace, requires=">=0.10.2")

    notice = check()
    assert notice is not None
    assert "alpha[/cyan] 0.1.0 → 0.2.0" in notice and "beta" not in notice
    assert "fast-agent plugins update" in notice
    authoritative = check_plugin_updates_in_roots(destination_roots=[root])
    assert [u.name for u in authoritative if is_update_applicable(u.status)] == ["alpha"]

    _publish(repo, marketplace, requires=">=0.11.0")
    notice = check()
    assert notice is not None
    assert "needs fast-agent >=0.11.0" in notice
    assert "fast-agent plugins update" not in notice


def test_update_notice_skips_older_published_version(repo: Path, tmp_path: Path) -> None:
    _write_plugin(repo, "alpha", version="0.4.2", reply="new")
    _commit(repo)
    marketplace = _publish(repo, tmp_path / "marketplace.json")
    home = tmp_path / "home"
    root = home / "plugins"
    (alpha,) = [
        p
        for p in parse_marketplace_plugins(
            json.loads(marketplace.read_text()), source_url=marketplace.as_posix()
        )
        if p.name == "alpha"
    ]
    install_marketplace_plugin_sync(alpha, destination_root=root)

    # Simulate a stale/cached marketplace advertising an older version with a different path_oid.
    stale_payload = json.loads(marketplace.read_text())
    for entry in stale_payload["command_plugins"]:
        if entry["name"] == "alpha":
            entry["version"] = "0.4.0"
            entry["path_oid"] = "1" * 40
    marketplace.write_text(json.dumps(stale_payload), encoding="utf-8")

    notice = check_for_update_notice(
        home=home,
        current_version="0.10.75",
        fetch_latest_version=lambda: "0.10.75",
        interval_seconds=0,
        plugin_roots=[root],
    )
    assert notice is None


def test_find_plugin_updates_preserves_recorded_catalog_url_for_split_branch_plugin(
    tmp_path: Path,
) -> None:
    root = tmp_path / "plugins"
    plugin_dir = root / "session-finder"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(
        "schema_version: 3\nname: session-finder\nversion: 0.4.2\ndescription: finder\n"
        "commands:\n  sessions:\n    description: Run\n    handler: ./commands.py:run\n",
        encoding="utf-8",
    )
    (plugin_dir / "commands.py").write_text("async def run(ctx):\n    return 'ok'\n", "utf-8")
    pinned_sha = "8671bab1e33273e60b5f5931ea83da92de00a6dd"
    recorded_catalog_url = (
        f"https://raw.githubusercontent.com/fast-agent-ai/card-packs/{pinned_sha}/marketplace.json"
    )
    write_installed_plugin_source(
        plugin_dir,
        InstalledPluginSource(
            schema_version=1,
            installed_via="marketplace",
            source_origin="remote",
            repo_url="https://github.com/fast-agent-ai/card-packs",
            repo_ref="release/v2",
            repo_path="plugins/session-finder",
            source_url=recorded_catalog_url,
            installed_commit="0539077e08c294588db9646a6f05757453203fa9",
            installed_path_oid="087e6e364bcab47d1b5d7aad64c35f4a8986eb6b",
            installed_revision="0539077e08c294588db9646a6f05757453203fa9",
            installed_at="2026-12-02T17:46:23Z",
            content_fingerprint="sha256:" + "0" * 64,
        ),
    )

    fetched_urls: list[str] = []

    def fake_fetch(url: str) -> dict[str, object]:
        fetched_urls.append(url)
        return {
            "command_plugins": [
                {
                    "name": "session-finder",
                    "description": "finder",
                    "repo_url": "https://github.com/fast-agent-ai/card-packs",
                    "repo_ref": "release/v2",
                    "repo_path": "plugins/session-finder",
                    "version": "0.4.3",
                    "path_oid": "9999999999999999999999999999999999999999",
                }
            ]
        }

    updates = find_plugin_updates([root], fetch_payload=fake_fetch, fast_agent_version="0.10.75")
    assert fetched_urls == [recorded_catalog_url]
    assert len(updates) == 1
    assert updates[0].available_version == "0.4.3"


@pytest.mark.parametrize(
    ("source_url", "repo_url", "repo_ref", "expected"),
    [
        (
            "https://raw.githubusercontent.com/fast-agent-ai/card-packs/8671bab1e33273e60b5f5931ea83da92de00a6dd/marketplace.json",
            "https://github.com/fast-agent-ai/card-packs",
            "main",
            "https://raw.githubusercontent.com/fast-agent-ai/card-packs/main/marketplace.json",
        ),
        (
            "https://github.com/fast-agent-ai/card-packs/blob/8671bab1e33273e60b5f5931ea83da92de00a6dd/marketplace.json",
            "https://github.com/fast-agent-ai/card-packs",
            "main",
            "https://raw.githubusercontent.com/fast-agent-ai/card-packs/main/marketplace.json",
        ),
        (
            "https://raw.githubusercontent.com/fast-agent-ai/card-packs/8671bab1e33273e60b5f5931ea83da92de00a6dd/marketplace.json",
            "https://github.com/fast-agent-ai/card-packs",
            "8671bab1e33273e60b5f5931ea83da92de00a6dd",
            "https://raw.githubusercontent.com/fast-agent-ai/card-packs/8671bab1e33273e60b5f5931ea83da92de00a6dd/marketplace.json",
        ),
        (
            "https://raw.githubusercontent.com/fast-agent-ai/card-packs/8671bab1e33273e60b5f5931ea83da92de00a6dd/catalog/marketplace.json",
            "https://github.com/fast-agent-ai/card-packs",
            "main",
            "https://raw.githubusercontent.com/fast-agent-ai/card-packs/main/catalog/marketplace.json",
        ),
        (
            "https://raw.githubusercontent.com/other/catalog/8671bab1e33273e60b5f5931ea83da92de00a6dd/marketplace.json",
            "https://github.com/fast-agent-ai/card-packs",
            "main",
            "https://raw.githubusercontent.com/other/catalog/8671bab1e33273e60b5f5931ea83da92de00a6dd/marketplace.json",
        ),
    ],
)
def test_resolve_tracking_marketplace_url(
    source_url: str, repo_url: str, repo_ref: str, expected: str
) -> None:
    assert (
        resolve_tracking_marketplace_url(source_url, repo_url=repo_url, repo_ref=repo_ref)
        == expected
    )


def test_recommended_offer_installs_once_and_retries_failed_fetch(
    repo: Path, tmp_path: Path
) -> None:
    marketplace = _publish(repo, tmp_path / "marketplace.json")
    global_home = tmp_path / "global"
    prompts: list[str] = []
    messages: list[str] = []

    def offer(*, url: str = marketplace.as_posix(), answer: bool = True, now: float = 0.0):
        offer_recommended_plugins(
            global_home=global_home,
            plugin_roots=[global_home / "plugins", tmp_path / "project" / "plugins"],
            marketplace_url=url,
            fetch_payload=partial(fetch_marketplace_payload, timeout_seconds=1),
            confirm=lambda prompt: prompts.append(prompt) or answer,
            echo=messages.append,
            now=now,
        )

    offer(url="http://127.0.0.1:9/marketplace.json")  # nothing listening
    offer(now=DAY / 2)  # failed fetches retry at most daily
    assert prompts == []

    offer(now=float("inf"))
    assert len(prompts) == 1 and "alpha — alpha plugin" in prompts[0]
    assert sorted(p.name for p in (global_home / "plugins").iterdir()) == ["alpha", "beta"]
    assert "beta" in (global_home / "fast-agent.yaml").read_text(encoding="utf-8")

    offer(now=float("inf"))
    assert len(prompts) == 1


def test_declined_offer_is_not_repeated(repo: Path, tmp_path: Path) -> None:
    marketplace = _publish(repo, tmp_path / "marketplace.json")
    global_home = tmp_path / "global"
    prompts: list[str] = []
    messages: list[str] = []
    for _ in range(2):
        offer_recommended_plugins(
            global_home=global_home,
            plugin_roots=[global_home / "plugins"],
            marketplace_url=marketplace.as_posix(),
            fetch_payload=partial(fetch_marketplace_payload, timeout_seconds=1),
            confirm=lambda prompt: prompts.append(prompt) or False,
            echo=messages.append,
        )

    assert len(prompts) == 1
    assert not (global_home / "plugins").exists()
    assert "plugins add --bundle recommended" in messages[0]


@pytest.mark.parametrize(
    ("requirement", "version", "expected"),
    [
        (">=0.10.2", "0.10.2", True),
        (">=0.10.2", "0.10.1", False),
        (">=0.10.2", "0.10.43.dev0", True),
        (">=0.10,<0.11", "0.10.9", True),
        (">=0.10,<0.11", "0.11.0", False),
        ("~=0.10", "0.10.5", False),  # unsupported operator: never guess
    ],
)
def test_requirement_satisfied(requirement: str, version: str, expected: bool) -> None:
    assert requirement_satisfied(requirement, version) is expected


def test_install_keeps_marketplace_ref_separate_from_plugin_ref(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fast_agent.marketplace.source_models import SourceCopyResult
    from fast_agent.plugins import operations as plugin_operations

    pinned_sha = "8671bab1e33273e60b5f5931ea83da92de00a6dd"
    pinned_source_url = (
        f"https://raw.githubusercontent.com/fast-agent-ai/card-packs/{pinned_sha}/marketplace.json"
    )
    plugin = MarketplacePlugin(
        name="alpha",
        description="alpha plugin",
        repo_url="https://github.com/fast-agent-ai/card-packs",
        repo_ref="release/v2",
        repo_path="plugins/alpha",
        source_url=pinned_source_url,
    )

    def fake_copy(
        _plugin: MarketplacePlugin,
        *,
        destination_dir: Path,
        pinned_revision: str | None = None,
    ) -> SourceCopyResult[str]:
        destination_dir.mkdir(parents=True, exist_ok=True)
        (destination_dir / "plugin.yaml").write_text(
            "schema_version: 1\nname: alpha\nversion: 1.0.0\ndescription: alpha\n"
            "commands:\n  alpha:\n    description: Run\n    handler: ./commands.py:run\n",
            encoding="utf-8",
        )
        (destination_dir / "commands.py").write_text(
            "async def run(ctx):\n    return 'ok'\n", "utf-8"
        )
        return SourceCopyResult(
            origin="remote",
            commit="a" * 40,
            path_oid="b" * 40,
        )

    monkeypatch.setattr(plugin_operations, "_copy_plugin_from_source", fake_copy)

    # Without an explicit marketplace_ref, retain the working commit-pinned source_url
    # rather than rewriting it to the plugin's release/v2 branch.
    install_dir = install_marketplace_plugin_sync(plugin, destination_root=tmp_path / "default")
    recorded = read_installed_plugin_source(install_dir)
    assert recorded.source is not None
    assert recorded.source.repo_ref == "release/v2"
    assert recorded.source.source_url == pinned_source_url

    # When the marketplace's own tracking ref is known, unpin to that ref, not plugin.repo_ref.
    tracked_dir = install_marketplace_plugin_sync(
        plugin,
        destination_root=tmp_path / "tracked",
        marketplace_ref="main",
    )
    tracked = read_installed_plugin_source(tracked_dir)
    assert tracked.source is not None
    assert tracked.source.repo_ref == "release/v2"
    assert (
        tracked.source.source_url
        == "https://raw.githubusercontent.com/fast-agent-ai/card-packs/main/marketplace.json"
    )


@pytest.mark.parametrize(
    ("installed", "available", "expected"),
    [
        ("1.2.0", "1.2.0-rc.1", True),
        ("1.2.0-rc.2", "1.2.0-rc.1", True),
        ("1.2.0-rc.1", "1.2.0", False),
        ("1.2.0-rc.1", "1.2.0-rc.2", False),
        ("1.2.0", "1.2.1-rc.1", False),
        ("1.2.0-custom", "1.1.0-custom", True),
        ("1.1.0-custom", "1.2.0-custom", False),
    ],
)
def test_is_downgrade_handles_prereleases_and_fallback(
    installed: str, available: str, expected: bool
) -> None:
    assert _is_downgrade(installed, available) is expected


def test_find_plugin_updates_suppresses_prerelease_downgrade(tmp_path: Path) -> None:
    root = tmp_path / "plugins"
    plugin_dir = root / "alpha"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "plugin.yaml").write_text(
        "schema_version: 1\nname: alpha\nversion: 1.2.0\ndescription: alpha\n"
        "commands:\n  alpha:\n    description: Run\n    handler: ./commands.py:run\n",
        encoding="utf-8",
    )
    (plugin_dir / "commands.py").write_text("async def run(ctx):\n    return 'ok'\n", "utf-8")
    source_url = "https://raw.githubusercontent.com/fast-agent-ai/card-packs/main/marketplace.json"
    write_installed_plugin_source(
        plugin_dir,
        InstalledPluginSource(
            schema_version=1,
            installed_via="marketplace",
            source_origin="remote",
            repo_url="https://github.com/fast-agent-ai/card-packs",
            repo_ref="main",
            repo_path="plugins/alpha",
            source_url=source_url,
            installed_commit="a" * 40,
            installed_path_oid="b" * 40,
            installed_revision="a" * 40,
            installed_at="2026-12-02T17:46:23Z",
            content_fingerprint="sha256:" + "0" * 64,
        ),
    )

    def fetch_rc(_url: str) -> dict[str, object]:
        return {
            "command_plugins": [
                {
                    "name": "alpha",
                    "description": "alpha",
                    "repo_url": "https://github.com/fast-agent-ai/card-packs",
                    "repo_ref": "main",
                    "repo_path": "plugins/alpha",
                    "version": "1.2.0-rc.1",
                    "path_oid": "c" * 40,
                }
            ]
        }

    assert find_plugin_updates([root], fetch_payload=fetch_rc, fast_agent_version="0.10.79") == []
