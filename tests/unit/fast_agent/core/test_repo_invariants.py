"""Executable repository invariants converted from unstructured agent-facing docs.

These tests mechanically enforce architectural boundaries, typing hygiene,
resource single-source-of-truth rules, and module naming conventions that
previously lived only as prose in AGENTS.md and typesafe.md.
"""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "src" / "fast_agent"
TESTS_ROOT = REPO_ROOT / "tests"

_BARE_TY_IGNORE_RE = re.compile(r"#\s*ty:\s*ignore(?:\s|$|#)")
_SRC_PATH_RE = re.compile(r"src/fast_agent/[A-Za-z0-9_./-]+\.py")

# Supporting runtime packages that must stay reusable across harness and adapters
# rather than coupling directly to terminal UI modules.
_UI_ISOLATED_PACKAGES = (
    "cards",
    "session",
    "history",
    "skills",
    "plugins",
    "marketplace",
)


def _iter_python_files(*roots: Path) -> list[Path]:
    files: list[Path] = []
    for root in roots:
        if root.exists():
            files.extend(sorted(root.rglob("*.py")))
    return files


def test_no_bare_ty_ignore_comments() -> None:
    """Require rule-specific `# ty: ignore[rule]` instead of bare `# ty: ignore`."""
    violations: list[str] = []
    this_file = Path(__file__).resolve()
    for py_file in _iter_python_files(SRC_ROOT, TESTS_ROOT):
        if py_file.resolve() == this_file:
            continue
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), start=1):
            if _BARE_TY_IGNORE_RE.search(line):
                rel = py_file.relative_to(REPO_ROOT)
                violations.append(f"{rel}:{lineno}: {line.strip()}")
    assert not violations, (
        "Use targeted `# ty: ignore[rule]` comments instead of bare `# ty: ignore`:\n"
        + "\n".join(violations)
    )


def test_ui_prompt_reserves_session_naming() -> None:
    """Reserve `session` for persisted chat/thread concepts; use `input*` in ui/prompt/."""
    prompt_dir = SRC_ROOT / "ui" / "prompt"
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted(prompt_dir.rglob("*.py"))
        if "session" in p.stem.lower()
    ]
    assert not offenders, (
        "Modules under src/fast_agent/ui/prompt/ must not use `session` in their filename "
        "(use `input*` for prompt-toolkit runtime modules):\n" + "\n".join(offenders)
    )


def test_supporting_runtime_packages_do_not_import_ui() -> None:
    """Supporting runtime packages must remain decoupled from `fast_agent.ui`."""
    violations: list[str] = []
    for pkg in _UI_ISOLATED_PACKAGES:
        pkg_dir = SRC_ROOT / pkg
        for py_file in _iter_python_files(pkg_dir):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "fast_agent.ui" or alias.name.startswith("fast_agent.ui."):
                            rel = py_file.relative_to(REPO_ROOT)
                            violations.append(f"{rel}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == "fast_agent.ui" or node.module.startswith("fast_agent.ui."):
                        rel = py_file.relative_to(REPO_ROOT)
                        violations.append(f"{rel}:{node.lineno}: from {node.module} import ...")
    assert not violations, (
        "Supporting runtime packages must not import fast_agent.ui:\n" + "\n".join(violations)
    )


def test_shared_resources_single_source_of_truth() -> None:
    """`resources/shared/` is the sole tracked source of truth; do not edit or track copies in src/."""
    src_shared = SRC_ROOT / "resources" / "shared"
    repo_shared = REPO_ROOT / "resources" / "shared"
    assert repo_shared.is_dir(), "Expected resources/shared/ directory to exist"

    # If a local editable build copied resources into src/fast_agent/resources/shared/,
    # ensure they match resources/shared/ byte-for-byte with no extra files.
    if src_shared.exists():
        repo_files = {p.relative_to(repo_shared) for p in repo_shared.rglob("*") if p.is_file()}
        src_files = {p.relative_to(src_shared) for p in src_shared.rglob("*") if p.is_file()}
        assert src_files == repo_files, (
            f"src/fast_agent/resources/shared/ diverged from resources/shared/: "
            f"extra={src_files - repo_files}, missing={repo_files - src_files}"
        )
        for rel in sorted(repo_files):
            assert (src_shared / rel).read_bytes() == (repo_shared / rel).read_bytes(), (
                f"Duplicate manual edit detected in src/fast_agent/resources/shared/{rel}; "
                "edit resources/shared/ instead."
            )

    # Ensure nothing under src/fast_agent/resources/shared/ is tracked in git.
    git_dir = REPO_ROOT / ".git"
    if git_dir.exists():
        result = subprocess.run(
            ["git", "ls-files", "src/fast_agent/resources/shared"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            tracked = [line for line in result.stdout.splitlines() if line.strip()]
            assert not tracked, (
                "Do not track generated copies under src/fast_agent/resources/shared/:\n"
                + "\n".join(tracked)
            )


def test_update_exceptions_referenced_paths_exist() -> None:
    """Keep docs/update-exceptions.md aligned with real source files."""
    exceptions_doc = REPO_ROOT / "docs" / "update-exceptions.md"
    if not exceptions_doc.exists():
        return
    referenced = sorted(set(_SRC_PATH_RE.findall(exceptions_doc.read_text(encoding="utf-8"))))
    assert referenced, "Expected docs/update-exceptions.md to reference src/fast_agent/*.py paths"
    missing = [p for p in referenced if not (REPO_ROOT / p).exists()]
    assert not missing, (
        "docs/update-exceptions.md references missing source files (update or remove stale entries):\n"
        + "\n".join(missing)
    )
