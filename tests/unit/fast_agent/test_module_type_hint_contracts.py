"""Runtime type-hint and cold-import contracts for modules with deferred annotations.

Adding a module to the guard is a one-line table addition.
"""

from __future__ import annotations

import importlib
import inspect
import subprocess
import sys
from typing import TYPE_CHECKING, get_type_hints

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

TYPE_HINT_MODULES = [
    "fast_agent.cards.manager",
    "fast_agent.session.trace_export_atif",
    "fast_agent.session.trace_export_codex",
    "fast_agent.session.trace_export_common",
    "fast_agent.session.trace_export_models",
    "fast_agent.session.trace_exporter",
    "fast_agent.tools.shell_display",
    "fast_agent.tools.shell_durable_bridge",
    "fast_agent.tools.shell_polling",
    "fast_agent.tools.shell_runtime",
]

REQUIRED_HINTS = [
    (
        "fast_agent.mcp.mcp_aggregator",
        "ServerStatus",
        {"server_name", "transport_channels", "app_integration_config"},
    ),
    ("fast_agent.mcp.mcp_aggregator", "ServerStats", {"call_counts", "last_call_at"}),
]

COLD_IMPORTS = [
    pytest.param(
        ["fast_agent.session"],
        [],
        {
            "fast_agent.session.ExportRequest": "target",
            "fast_agent.session.ResolvedSessionExport": "history",
        },
        id="trace-export-models",
    ),
    pytest.param(
        [
            "fast_agent.tools.shell_polling",
            "fast_agent.tools.shell_display",
            "fast_agent.tools.shell_durable_bridge",
            "fast_agent.tools.shell_runtime",
        ],
        ["anthropic", "openai", "fast_agent.agents.mcp_agent"],
        {},
        id="shell-runtime-collaborators",
    ),
]


def _hinted_callables(module: ModuleType) -> Iterator[object]:
    """Yield module-defined and ``__all__``-exported classes/functions plus fast-agent methods."""
    exported = getattr(module, "__all__", ())
    for name in exported:
        assert hasattr(module, name), f"Missing export in {module.__name__}: {name}"
    for name, obj in vars(module).items():
        if getattr(obj, "__module__", None) != module.__name__ and name not in exported:
            continue
        if inspect.isfunction(obj):
            yield obj
        elif inspect.isclass(obj):
            yield obj
            for _, member in inspect.getmembers(obj):
                if isinstance(member, property):
                    member = member.fget
                if inspect.isfunction(member) and member.__module__.startswith("fast_agent."):
                    yield member


@pytest.mark.parametrize("module_name", TYPE_HINT_MODULES)
def test_module_members_resolve_runtime_type_hints(module_name: str) -> None:
    for obj in _hinted_callables(importlib.import_module(module_name)):
        assert isinstance(get_type_hints(obj), dict)


@pytest.mark.parametrize(
    ("module_name", "attr", "fields"),
    REQUIRED_HINTS,
    ids=[f"{attr}" for _, attr, _ in REQUIRED_HINTS],
)
def test_models_expose_required_runtime_type_hints(
    module_name: str, attr: str, fields: set[str]
) -> None:
    hints = get_type_hints(getattr(importlib.import_module(module_name), attr))
    assert fields <= hints.keys()


@pytest.mark.parametrize(("modules", "forbidden", "hinted_fields"), COLD_IMPORTS)
def test_cold_import_in_fresh_interpreter(
    modules: list[str], forbidden: list[str], hinted_fields: dict[str, str]
) -> None:
    lines = ["import importlib, sys", "from typing import get_type_hints"]
    lines += [f"importlib.import_module({name!r})" for name in modules]
    lines += [f"assert {name!r} not in sys.modules, {name!r}" for name in forbidden]
    for qualname, field in hinted_fields.items():
        module_name, attr = qualname.rsplit(".", 1)
        lines.append(
            f"assert {field!r} in get_type_hints("
            f"getattr(sys.modules[{module_name!r}], {attr!r})), {qualname!r}"
        )

    result = subprocess.run(
        [sys.executable, "-c", "\n".join(lines)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
