from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_readme_documents_first_install_and_update_paths() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")

    assert "# First-time install\nuv tool install -U fast-agent-mcp" in readme
    assert "After installation, upgrade fast-agent with:" in readme
    assert "```bash\nfast-agent update\n```" in readme


def test_installation_guide_preserves_python_variant_and_update_path() -> None:
    guide = (ROOT / "docs/docs/getting_started/installation.md").read_text(
        encoding="utf-8"
    )

    assert "For a first-time installation, install the CLI:" in guide
    assert "uv tool install fast-agent-mcp -U" in guide
    assert "uv tool install fast-agent-mcp -U --python 3.12" in guide
    assert "first-time install" in guide
    assert "After installation, upgrade fast-agent with:" in guide
    assert "```bash\nfast-agent update\n```" in guide
