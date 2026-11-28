"""Contract tests for runtime type introspection on card manager exports."""

from __future__ import annotations

import dataclasses
import inspect
import typing

from pydantic import TypeAdapter

from fast_agent.cards import manager


def test_manager_public_exports_resolve_runtime_type_hints() -> None:
    module_namespace = vars(manager)
    for name in manager.__all__:
        assert name in module_namespace, f"Missing export in manager: {name}"
        exported = module_namespace[name]
        if inspect.isfunction(exported) or inspect.isclass(exported):
            hints = typing.get_type_hints(exported)
            assert isinstance(hints, dict)


def test_manager_exported_dataclasses_build_pydantic_json_schemas() -> None:
    module_namespace = vars(manager)
    dataclass_exports = [
        module_namespace[name]
        for name in manager.__all__
        if isinstance(module_namespace[name], type)
        and dataclasses.is_dataclass(module_namespace[name])
    ]
    assert dataclass_exports
    for model_cls in dataclass_exports:
        schema = TypeAdapter(model_cls).json_schema()
        assert schema["type"] == "object"
