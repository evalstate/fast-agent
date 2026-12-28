from typing import Any

import pytest

from fast_agent.plugins.marketplace import parse_marketplace_plugins

_REPO = "https://github.com/example/card-packs"
_REGISTRY = "https://example.com/marketplace.json"


@pytest.mark.parametrize(
    ("payload", "source_url"),
    [
        pytest.param(
            {
                "entries": [
                    {
                        "name": f"ignored-{kind}",
                        "kind": kind,
                        "repo_url": _REPO,
                        "repo_path": f"packs/{kind}",
                    }
                    for kind in ("card", "card_pack", "card-pack", "bundle")
                ]
            },
            _REGISTRY,
            id="ignores_card_pack_only_entries",
        ),
        pytest.param(
            {
                "command_plugins": [
                    {"name": "../../outside", "repo_url": _REPO, "repo_path": "plugin.yaml"}
                ]
            },
            None,
            id="rejects_traversal_entry_name",
        ),
        pytest.param(
            {"entries": [{"name": "finder", "kind": "plugin", "repo_path": "plugins/finder"}]},
            _REGISTRY,
            id="does_not_treat_registry_url_as_repo_url",
        ),
    ],
)
def test_parse_plugin_marketplace_yields_no_plugins(
    payload: object, source_url: str | None
) -> None:
    kwargs = {"source_url": source_url} if source_url is not None else {}
    assert parse_marketplace_plugins(payload, **kwargs) == []


def test_parse_plugin_marketplace_reads_command_plugins() -> None:
    plugins = parse_marketplace_plugins(
        {
            "entries": [
                {
                    "name": "hf-codemode",
                    "kind": "card",
                    "repo_url": _REPO,
                    "repo_path": "packs/hf-codemode",
                }
            ],
            "command_plugins": [
                {"name": "finder", "repo_url": _REPO, "repo_path": "plugins/finder"}
            ],
        },
        source_url=_REGISTRY,
    )

    assert [plugin.name for plugin in plugins] == ["finder"]


@pytest.mark.parametrize(
    ("payload", "source_url", "expected"),
    [
        pytest.param(
            {
                "entries": [
                    {
                        "name": "finder",
                        "kind": "plugin",
                        "repo_url": _REPO,
                        "repo_path": "plugins/finder",
                    }
                ]
            },
            _REGISTRY,
            {"name": "finder", "repo_path": "plugins/finder"},
            id="reads_generic_plugin_entries",
        ),
        pytest.param(
            {"command_plugins": [{"repo_url": _REPO, "repo_path": "plugins/finder/plugin.yaml"}]},
            _REGISTRY,
            {"name": "finder", "install_dir_name": "finder"},
            id="names_manifest_file_path_from_parent_dir",
        ),
        pytest.param(
            {"command_plugins": [{"repo_url": _REPO, "repo_path": r"plugins\finder\plugin.yaml"}]},
            _REGISTRY,
            {
                "name": "finder",
                "install_dir_name": "finder",
                "repo_path": "plugins/finder/plugin.yaml",
            },
            id="names_normalized_manifest_path_from_parent_dir",
        ),
        pytest.param(
            {"entries": [{"name": "finder", "repo_url": _REPO, "source": "plugins/finder"}]},
            _REGISTRY,
            {"repo_url": _REPO, "repo_path": "plugins/finder", "source_url": _REGISTRY},
            id="treats_relative_source_as_repo_path",
        ),
        pytest.param(
            {
                "entries": [
                    {
                        "name": "finder",
                        "source": "git@github.com:example/card-packs.git",
                        "repo_path": "plugins/finder",
                    }
                ]
            },
            _REGISTRY,
            {"repo_url": "git@github.com:example/card-packs.git", "repo_path": "plugins/finder"},
            id="treats_scp_source_as_repo_url",
        ),
        pytest.param(
            {
                "entries": [
                    {
                        "name": "finder",
                        "source_url": "/tmp/card-packs",
                        "repo_path": "plugins/finder",
                    }
                ]
            },
            _REGISTRY,
            {
                "repo_url": "/tmp/card-packs",
                "repo_path": "plugins/finder",
                "source_url": "/tmp/card-packs",
            },
            id="treats_local_source_url_as_repo_url",
        ),
        pytest.param(
            [{"name": "foo", "url": "docs/foo", "source": "plugins/foo"}],
            "https://github.com/acme/plugins/blob/main/marketplace.json",
            {
                "repo_url": "https://github.com/acme/plugins",
                "repo_ref": "main",
                "repo_path": "plugins/foo",
            },
            id="ignores_non_git_url_when_source_path_uses_registry_repo",
        ),
        pytest.param(
            [
                {
                    "name": "two",
                    "path": "packs/one",
                    "source": "https://github.com/acme/other/tree/dev/packs/two",
                }
            ],
            "https://github.com/acme/packs/blob/main/marketplace.json",
            {
                "repo_url": "https://github.com/acme/other",
                "repo_ref": "dev",
                "repo_path": "packs/two",
            },
            id="prefers_github_tree_source_over_context_repo_and_path",
        ),
    ],
)
def test_parse_plugin_marketplace_single_plugin(
    payload: Any, source_url: str, expected: dict[str, object]
) -> None:
    plugins = parse_marketplace_plugins(payload, source_url=source_url)

    assert len(plugins) == 1
    assert {field: getattr(plugins[0], field) for field in expected} == expected
