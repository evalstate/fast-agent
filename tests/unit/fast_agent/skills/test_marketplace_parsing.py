from __future__ import annotations

from typing import Any

import pytest

from fast_agent.skills.marketplace_parsing import parse_marketplace_payload

_REPO = "https://github.com/example/skills"
_REGISTRY = "https://example.com/marketplace.json"


def _entry(**fields: Any) -> dict[str, Any]:
    return {"entries": [fields]}


def _bundle(source: object, skills: list[str] | None, *, name: str = "Useful Bundle") -> dict:
    plugin: dict[str, Any] = {"name": name, "source": source}
    if skills is not None:
        plugin["skills"] = skills
    return {"plugins": [plugin]}


def _github(path: str, repo: str = "example/skills") -> dict[str, str]:
    return {"source": "github", "repo": repo, "path": path}


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param("not a marketplace", id="invalid_payload_shape"),
        pytest.param(
            _entry(name="../../outside", repo_url=_REPO, repo_path="."),
            id="traversal_entry_name",
        ),
        pytest.param(
            {
                "metadata": {"pluginRoot": "../outside"},
                **_bundle(_github("bundle-root"), ["alpha"]),
            },
            id="traversal_plugin_root",
        ),
        pytest.param(
            _entry(name="alpha", repo=_REPO, source="../outside"),
            id="traversal_source_path",
        ),
        pytest.param(
            _bundle(_github("bundle-root"), ["../alpha"]), id="traversal_bundle_skill_path"
        ),
        pytest.param(_bundle(_github("../outside"), ["alpha"]), id="traversal_plugin_source_path"),
    ],
)
def test_parse_marketplace_payload_rejects(payload: object) -> None:
    assert parse_marketplace_payload(payload) == []


@pytest.mark.parametrize(
    ("payload", "source_url", "expected"),
    [
        pytest.param(
            _entry(repo_url=_REPO, repo_path="skills/alpha"),
            None,
            {"name": "alpha"},
            id="derives_fallback_name_from_repo_path_leaf",
        ),
        pytest.param(
            _entry(repo_url=_REPO, repo_path=r"skills\alpha\SKILL.md"),
            None,
            {"name": "alpha", "repo_path": "skills/alpha/SKILL.md"},
            id="derives_fallback_name_from_manifest_parent",
        ),
        pytest.param(
            _bundle(_github("bundle-root"), [r"nested\beta\SKILL.md"]),
            None,
            {"name": "beta", "repo_path": "bundle-root/nested/beta/SKILL.md"},
            id="names_backslash_manifest_paths_from_parent_dir",
        ),
        pytest.param(
            _bundle(_github("skills/alpha"), ["./"], name="alpha"),
            None,
            {"name": "alpha", "repo_path": "skills/alpha"},
            id="names_current_dir_skill_from_source_path",
        ),
        pytest.param(
            _bundle(_github("bundle-root", repo=_REPO), ["alpha"]),
            None,
            {"repo_url": _REPO, "repo_path": "bundle-root/alpha"},
            id="keeps_full_github_repo_url_for_plugin_bundle",
        ),
        pytest.param(
            _bundle(_github("bundle-root", repo=f"  {_REPO}  "), ["alpha"]),
            None,
            {"repo_url": _REPO},
            id="trims_full_github_repo_url_for_plugin_bundle",
        ),
        pytest.param(
            _bundle("git@github.com:example/skills.git", ["alpha"]),
            None,
            {"repo_url": "git@github.com:example/skills.git", "repo_path": "alpha"},
            id="treats_scp_plugin_source_as_repo_url",
        ),
        pytest.param(
            _entry(name="alpha", source_url="/tmp/skills", repo_path="skills/alpha"),
            _REGISTRY,
            {"repo_url": "/tmp/skills", "repo_path": "skills/alpha", "source_url": "/tmp/skills"},
            id="treats_local_source_url_as_repo_url",
        ),
        pytest.param(
            _entry(name="alpha", repo_url=_REPO, repo_path="skills/alpha"),
            _REGISTRY,
            {"repo_url": _REPO, "source_url": _REGISTRY},
            id="preserves_marketplace_source_url",
        ),
        pytest.param(
            _bundle("https://github.com/org/repo/tree/main/plugins/app", ["alpha"]),
            None,
            {
                "repo_url": "https://github.com/org/repo",
                "repo_ref": "main",
                "repo_path": "plugins/app/alpha",
            },
            id="expands_github_tree_plugin_source",
        ),
        pytest.param(
            _entry(name="alpha", repo=_REPO, source="./bundles\\alpha"),
            None,
            {"repo_path": "bundles/alpha/skills/alpha"},
            id="normalizes_source_path_with_shared_rules",
        ),
        pytest.param(
            _entry(name="foo", repo=_REPO, source="skills/foo"),
            None,
            {"repo_path": "skills/foo"},
            id="keeps_root_skills_source_path",
        ),
        pytest.param(
            _entry(name="foo", repo=_REPO, source="examples/skills/foo"),
            None,
            {"repo_path": "examples/skills/foo"},
            id="keeps_nested_skills_source_path",
        ),
        pytest.param(
            _bundle(_github("skills/session-investigator"), None, name="session-investigator"),
            None,
            {"name": "session-investigator", "bundle_name": None},
            id="does_not_label_unexpanded_plugin_as_bundle",
        ),
    ],
)
def test_parse_marketplace_payload_single_skill(
    payload: dict[str, Any], source_url: str | None, expected: dict[str, object]
) -> None:
    kwargs = {"source_url": source_url} if source_url is not None else {}
    skills = parse_marketplace_payload(payload, **kwargs)

    assert len(skills) == 1
    assert {field: getattr(skills[0], field) for field in expected} == expected


def test_parse_marketplace_payload_does_not_hide_entry_conversion_failures(
    monkeypatch,
) -> None:
    import fast_agent.skills.marketplace_parsing as parser

    def fail_entry(_entry: object) -> None:
        raise RuntimeError("entry conversion failed")

    monkeypatch.setattr(parser, "_skill_from_entry_model", fail_entry)

    with pytest.raises(RuntimeError, match="entry conversion failed"):
        parse_marketplace_payload(_entry(repo_url=_REPO, repo_path="skills/alpha"))


def test_parse_marketplace_payload_expands_plugin_bundle_entries() -> None:
    payload = {
        "metadata": {"pluginRoot": "bundles"},
        "plugins": [
            {
                "name": "Useful Bundle",
                "description": "Helpful tools",
                "source": {
                    "source": "github",
                    "repo": "example/skills",
                    "ref": "main",
                    "path": "  bundle-root  ",
                },
                "skills": ["  alpha  ", " nested/beta "],
            }
        ],
    }

    skills = parse_marketplace_payload(payload)

    assert [skill.name for skill in skills] == ["alpha", "beta"]
    assert [skill.repo_path for skill in skills] == [
        "bundles/bundle-root/alpha",
        "bundles/bundle-root/nested/beta",
    ]
    assert all(skill.repo_url == _REPO for skill in skills)
    assert all(skill.bundle_name == "Useful Bundle" for skill in skills)


def test_parse_marketplace_payload_preserves_explicit_skills_with_plugins() -> None:
    payload = {
        "skills": [{"name": "explicit", "repo_url": _REPO, "repo_path": "skills/explicit"}],
        **_bundle(_github("bundle-root"), ["alpha"]),
    }

    skills = parse_marketplace_payload(payload)

    assert [skill.name for skill in skills] == ["explicit", "alpha"]
    assert [skill.repo_path for skill in skills] == ["skills/explicit", "bundle-root/alpha"]


def test_parse_marketplace_payload_names_manifest_file_skills_from_parent_dir() -> None:
    skills = parse_marketplace_payload(
        _bundle(_github("bundle-root"), ["alpha/SKILL.md", "nested/beta/skill.md"])
    )

    assert [skill.name for skill in skills] == ["alpha", "beta"]
    assert [skill.repo_path for skill in skills] == [
        "bundle-root/alpha/SKILL.md",
        "bundle-root/nested/beta/skill.md",
    ]
