from __future__ import annotations

import importlib.util
import inspect
import re
from pathlib import Path
from typing import TYPE_CHECKING

from fast_agent.types import RequestParams

if TYPE_CHECKING:
    from types import ModuleType


def _load_generator() -> ModuleType:
    path = Path(__file__).parents[2] / "docs" / "generate_reference_docs.py"
    spec = importlib.util.spec_from_file_location("generate_reference_docs", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_field_default_text_renders_default_factories() -> None:
    generator = _load_generator()

    assert generator._field_default_text(RequestParams.model_fields["messages"]) == "`[]`"
    assert generator._field_default_text(RequestParams.model_fields["template_vars"]) == "`{}`"


def test_clean_signature_text_removes_noisy_module_prefixes() -> None:
    generator = _load_generator()

    cleaned = generator._clean_signature_text(
        "collections.abc.Callable[[typing.Any], collections.abc.Coroutine[typing.Any, typing.Any, str]]"
    )

    assert "collections.abc.Callable" not in cleaned
    assert "collections.abc.Coroutine" not in cleaned
    assert "typing.Any" not in cleaned
    assert cleaned == "Callable[[Any], Coroutine[Any, Any, str]]"


def test_workflow_return_annotation_wraps_common_decorator_return() -> None:
    generator = _load_generator()

    wrapped = generator._wrap_workflow_return_annotation(
        "Callable[[Callable[~P, Coroutine[Any, Any, +R]]], Callable[~P, Coroutine[Any, Any, +R]]]"
    )

    assert wrapped == (
        "Callable[\n"
        "    [Callable[~P, Coroutine[Any, Any, +R]]],\n"
        "    Callable[~P, Coroutine[Any, Any, +R]],\n"
        "]"
    )


def test_compact_signature_defaults_elides_long_string_defaults() -> None:
    generator = _load_generator()

    def func(instruction: str = "line one\nline two") -> None:
        pass

    compact = generator._compact_signature_defaults(inspect.signature(func))

    assert compact.parameters["instruction"].default == "..."


def test_prefixed_method_signatures_wrap_to_documented_width() -> None:
    from fast_agent.integrations.gepa import FastAgentRowWiseBatchAdapter

    generator = _load_generator()

    signatures = [
        generator._format_method_signature(
            "adapter.evaluate",
            FastAgentRowWiseBatchAdapter.evaluate,
        ),
        generator._format_method_signature(
            "adapter.make_reflective_dataset",
            FastAgentRowWiseBatchAdapter.make_reflective_dataset,
        ),
    ]

    assert all("\n" in signature for signature in signatures)
    assert all(
        len(line) <= generator.SIGNATURE_MAX_WIDTH
        for signature in signatures
        for line in signature.splitlines()
    )


def test_current_model_table_uses_current_catalog_entries() -> None:
    generator = _load_generator()

    table = generator.generate_current_model_table("openai")

    assert "| `gpt-4.1` | `openai.gpt-4.1` | — |" in table
    assert "| `gpt-4.1-mini` | `openai.gpt-4.1-mini` | Fast |" in table


def test_models_reference_uses_reasoning_query_parameter() -> None:
    generator = _load_generator()

    reference = generator.generate_models_reference()

    assert "Example: `grok?reasoning=high`" in reference
    assert "Example: `grok.high`" not in reference
    astra = next(line for line in reference.splitlines() if line.startswith("| `astra` |"))
    assert "`codexresponses`" in astra and "`persistent`" in astra
    public = next(line for line in reference.splitlines() if line.startswith("| `gpt63astra` |"))
    assert "`responses`" in public and "`persistent`" in public


def test_models_reference_examples_select_the_advertised_route() -> None:
    from fast_agent.llm.model_factory import ModelFactory

    reference = _load_generator().generate_models_reference()
    rows = [line for line in reference.splitlines() if line.startswith("| `")]
    assert rows
    for row in rows:
        label, provider, *_ = re.findall(r"`([^`]+)`", row)
        selected = ModelFactory.parse_model_string(label, presets=ModelFactory.MODEL_PRESETS)
        assert selected.provider.config_name == provider, label
        for example in re.findall(r"Example: `([^`]+)`", row):
            parsed = ModelFactory.parse_model_string(example, presets=ModelFactory.MODEL_PRESETS)
            assert (parsed.provider, parsed.model_name) == (selected.provider, selected.model_name)

    assert "| `hf.google/gemma-4-31b-it` | `hf` |" in reference


def test_compaction_snippets_use_compaction_settings_defaults() -> None:
    from fast_agent.config import CompactionSettings

    generator = _load_generator()
    defaults = CompactionSettings()

    snippet = generator.generate_compaction_config_snippet()
    table = generator.generate_compaction_settings_reference()

    assert re.search(rf"auto:\s+{str(defaults.auto).lower()}\b", snippet)
    assert re.search(r"# threshold:\s+null\b", snippet)
    assert re.search(rf"keep_turns:\s+{defaults.keep_turns}\b", snippet)
    assert re.search(r"prompt:\s+null\b", snippet)

    for field_name in CompactionSettings.model_fields:
        assert f"`compaction.{field_name}`" in table


def test_cache_warm_snippets_use_settings_defaults_and_descriptions() -> None:
    import yaml

    from fast_agent.config import CacheWarmSettings

    generator = _load_generator()
    defaults = CacheWarmSettings()
    snippet = generator.generate_cache_warm_config_snippet()
    table = generator.generate_cache_warm_settings_reference()

    config = yaml.safe_load(snippet.split("```yaml\n", 1)[1].split("```", 1)[0])
    assert config["cache_warm"] == defaults.model_dump(exclude_none=True)
    assert re.search(r"# interval_seconds:\s+null\b", snippet)

    for name, field in CacheWarmSettings.model_fields.items():
        value = yaml.safe_dump(defaults.model_dump()[name]).splitlines()[0]
        assert f"| `cache_warm.{name}` | `{value}` | {field.description} |" in table


def test_tui_reference_includes_managed_process_settings() -> None:
    from fast_agent.config import ShellSettings

    generator = _load_generator()
    defaults = ShellSettings()
    table = generator.generate_tui_runtime_reference()

    assert "`shell_execution.process_poll_max_wait_seconds`" in table
    assert f"`{defaults.process_poll_max_wait_seconds}`" in table
    assert "`shell_execution.managed_process_poll_history_folding`" in table
    assert f"`{defaults.managed_process_poll_history_folding}`" in table


def test_ptc_model_defaults_snippet_is_current() -> None:
    generator = _load_generator()
    path = Path(__file__).parents[2] / "docs/docs/_generated/ptc_model_defaults.md"
    assert path.read_text() == generator.generate_ptc_model_defaults_snippet(), (
        "PTC defaults changed; run uv run scripts/docs.py generate"
    )


def test_ptc_model_defaults_match_catalog_policy() -> None:
    from fast_agent.llm.model_database import ModelDatabase

    snippet = _load_generator().generate_ptc_model_defaults_snippet()
    documented = set(re.findall(r"^- `([^`]+)`$", snippet, re.MULTILINE))
    assert documented <= set(ModelDatabase.MODELS)
    for name in ModelDatabase.MODELS:
        params = ModelDatabase.get_model_params(name)
        assert params is not None
        assert (name not in documented) is params.ptc_enabled, name
    overrides = {
        route: value == "on"
        for route, value in re.findall(r"^- `([^`]+)`: \*\*(on|off)\*\*$", snippet, re.MULTILINE)
    }
    for provider, name in ModelDatabase._PROVIDER_MODEL_OVERRIDES:
        params = ModelDatabase.get_model_params(name, provider=provider)
        assert params is not None
        route = f"{provider.value}.{name}"
        assert overrides.pop(route, name not in documented) is params.ptc_enabled, route
    assert not overrides, f"Unknown provider defaults: {overrides}"
