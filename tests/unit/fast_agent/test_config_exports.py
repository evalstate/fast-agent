"""Contract tests for the fast_agent.config package facade, DAG, and runtime schemas."""

import ast
import inspect
import typing
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

import fast_agent
import fast_agent.config as config_module
from fast_agent.config import Settings, get_settings, update_global_settings
from fast_agent.config import loading as loading_module


def test_config_package_internal_imports_are_acyclic() -> None:
    package_dir = Path(config_module.__file__).resolve().parent
    edges: dict[str, set[str]] = {}

    for module_path in sorted(package_dir.glob("*.py")):
        module_name = module_path.stem
        deps: set[str] = set()
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1 and node.module:
                    deps.add(node.module.split(".")[0])
                elif node.module and node.module.startswith("fast_agent.config."):
                    deps.add(node.module.split(".")[2])
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("fast_agent.config."):
                        deps.add(alias.name.split(".")[2])
        deps.discard(module_name)
        edges[module_name] = deps

    state: dict[str, int] = {}

    def visit(node: str) -> None:
        current = state.get(node, 0)
        assert current != 1, f"Import cycle detected in fast_agent.config involving {node}"
        if current == 2:
            return
        state[node] = 1
        for dep in edges.get(node, ()):
            visit(dep)
        state[node] = 2

    for mod in edges:
        visit(mod)


def test_config_all_excludes_private_names_and_keeps_seams_importable() -> None:
    assert all(not name.startswith("_") for name in config_module.__all__)
    assert callable(config_module._enabled_plugin_sources)
    assert callable(config_module._load_enabled_plugin_contributions_from_root)
    assert config_module._EnabledPluginSources is not None


def test_all_exported_config_models_resolve_type_hints_and_json_schema() -> None:
    models = [
        getattr(config_module, name)
        for name in config_module.__all__
        if inspect.isclass(getattr(config_module, name))
        and issubclass(getattr(config_module, name), BaseModel)
    ]
    assert len(models) >= 56

    for model_cls in models:
        hints = typing.get_type_hints(model_cls)
        schema = model_cls.model_json_schema()
        assert isinstance(hints, dict)
        assert schema.get("title") == model_cls.__name__


def test_top_level_fast_agent_config_lazy_exports_resolve() -> None:
    for symbol in fast_agent.__all__:
        resolved = getattr(fast_agent, symbol)
        assert resolved is not None


def test_global_settings_cache_is_single_source_of_truth_and_accepts_stubs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config_module, "_settings", None)
    assert "_fallback_settings" not in loading_module.__dict__

    manual = Settings(default_model="passthrough")
    update_global_settings(manual)
    assert config_module._settings is manual
    assert get_settings() is manual

    # Non-Settings test double placed on config_module._settings is returned directly
    stub = SimpleNamespace(_fast_agent_settings_source="manual", default_model="stub-model")
    monkeypatch.setattr(config_module, "_settings", stub)
    assert get_settings() is stub

    # Resetting config_module._settings to None leaves no secondary cached copy
    monkeypatch.setattr(config_module, "_settings", None)
    assert loading_module._get_cached_settings() is None
    discovered = get_settings(no_home=True)
    assert isinstance(discovered, Settings)
    assert config_module._settings is discovered
