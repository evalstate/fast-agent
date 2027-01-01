"""Executable repository invariants converted from unstructured agent-facing docs.

These tests mechanically enforce architectural boundaries, typing hygiene,
resource single-source-of-truth rules, and module naming conventions that
previously lived only as prose in AGENTS.md and typesafe.md.
"""

from __future__ import annotations

import ast
import re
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
        "Reserve `session` for saved conversations. Use `input*` for prompt input modules.\n"
        + "\n".join(offenders)
    )


def _module_package_parts(py_file: Path) -> tuple[str, ...]:
    return py_file.relative_to(SRC_ROOT.parent).parent.parts


def _resolve_import_from_module(node: ast.ImportFrom, package_parts: tuple[str, ...]) -> str:
    if node.level == 0:
        return node.module or ""
    keep = len(package_parts) - (node.level - 1)
    base = package_parts[: max(keep, 0)]
    if node.module:
        return ".".join((*base, node.module))
    return ".".join(base)


def _find_ui_imports(
    source: str, package_parts: tuple[str, ...], label: str, *, forbidden: str = "fast_agent.ui"
) -> list[str]:
    tree = ast.parse(source, filename=label)
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = _resolve_import_from_module(node, package_parts)
            imports = [f"{module}.{alias.name}" for alias in node.names]
        else:
            continue
        for name in imports:
            if name == forbidden or name.startswith(forbidden + "."):
                violations.append(f"{label}:{node.lineno}: {name}")
    return violations


def test_mcp_aggregator_has_no_direct_console_dependency() -> None:
    """Report recovery via progress events, not the shared UI console."""
    path = SRC_ROOT / "mcp" / "mcp_aggregator.py"
    violations = _find_ui_imports(
        path.read_text(encoding="utf-8"),
        _module_package_parts(path),
        str(path.relative_to(REPO_ROOT)),
        forbidden="fast_agent.ui.console",
    )
    assert not violations, violations


def test_supporting_runtime_packages_do_not_import_ui() -> None:
    """Supporting runtime packages must remain decoupled from `fast_agent.ui`."""
    violations: list[str] = []
    for pkg in _UI_ISOLATED_PACKAGES:
        pkg_dir = SRC_ROOT / pkg
        for py_file in _iter_python_files(pkg_dir):
            rel = str(py_file.relative_to(REPO_ROOT))
            violations.extend(
                _find_ui_imports(
                    py_file.read_text(encoding="utf-8"),
                    _module_package_parts(py_file),
                    rel,
                )
            )
    assert not violations, (
        "Supporting runtime packages must not import fast_agent.ui:\n" + "\n".join(violations)
    )


def test_ui_import_detector_catches_relative_and_package_imports() -> None:
    pkg = ("fast_agent", "core")
    assert _find_ui_imports("from ..ui import console_display\n", pkg, "a.py")
    assert _find_ui_imports("from .. import ui\n", pkg, "b.py")
    assert _find_ui_imports("from fast_agent import ui\n", pkg, "c.py")
    assert _find_ui_imports("import fast_agent.ui.console\n", pkg, "d.py")
    assert not _find_ui_imports("from ..llm import provider_types\n", pkg, "e.py")


def test_shared_resources_single_source_of_truth() -> None:
    """`src/fast_agent/resources/shared/` is the sole source of truth for bundled shared resources."""
    src_shared = SRC_ROOT / "resources" / "shared"
    repo_shared = REPO_ROOT / "resources" / "shared"
    assert src_shared.is_dir(), "Expected src/fast_agent/resources/shared/ directory to exist"
    assert not repo_shared.exists(), (
        "Do not duplicate shared resources under root resources/shared/; "
        "edit src/fast_agent/resources/shared/ directly."
    )


def test_update_exceptions_referenced_paths_exist() -> None:
    """Keep docs/update-exceptions.md aligned with real source files."""
    exceptions_doc = REPO_ROOT / "docs" / "update-exceptions.md"
    assert exceptions_doc.is_file(), f"Expected workaround register to exist: {exceptions_doc}"
    referenced = sorted(set(_SRC_PATH_RE.findall(exceptions_doc.read_text(encoding="utf-8"))))
    assert referenced, "Expected docs/update-exceptions.md to reference src/fast_agent/*.py paths"
    missing = [p for p in referenced if not (REPO_ROOT / p).exists()]
    assert not missing, (
        "docs/update-exceptions.md references missing source files (update or remove stale entries):\n"
        + "\n".join(missing)
    )
