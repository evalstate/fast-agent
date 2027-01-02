from copy import deepcopy
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.schema_sanitizer import (
    sanitize_response_format_schema,
    sanitize_tool_input_schema,
    should_strip_tool_schema_defaults,
)
from fast_agent.llm.provider_types import Provider


class StructuredSample(BaseModel):
    name: str
    count: int = 3
    tags: dict[str, str]


def test_sanitize_tool_input_schema_removes_default_recursively() -> None:
    schema = {
        "type": "object",
        "properties": {
            "seed": {
                "type": "integer",
                "description": "Seed for reproducible generation",
                "default": 42,
            },
            "nested": {
                "type": "object",
                "properties": {
                    "count": {
                        "type": "integer",
                        "default": 1,
                    }
                },
            },
        },
    }

    sanitized = sanitize_tool_input_schema(schema)

    seed_schema = sanitized["properties"]["seed"]
    nested_count_schema = sanitized["properties"]["nested"]["properties"]["count"]

    assert "default" not in seed_schema
    assert "default" not in nested_count_schema
    assert seed_schema["type"] == "integer"


def test_sanitize_response_format_schema_requires_all_properties() -> None:
    schema = {
        "type": "object",
        "properties": {
            "value": {"type": "string"},
            "context": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
            },
        },
        "required": ["value"],
    }

    sanitized = sanitize_response_format_schema(schema)

    assert sanitized["required"] == ["value", "context"]
    assert sanitized["additionalProperties"] is False
    assert "default" not in sanitized["properties"]["context"]


def test_sanitize_response_format_schema_preserves_typed_mapping() -> None:
    schema = StructuredSample.model_json_schema()

    sanitized = sanitize_response_format_schema(schema)

    assert sanitized["required"] == ["name", "count", "tags"]
    assert sanitized["properties"]["tags"]["additionalProperties"] == {"type": "string"}
    assert schema["required"] == ["name", "tags"]


def test_strict_response_format_uses_any_of_for_disjoint_tagged_variants() -> None:
    class Success(BaseModel):
        kind: Literal["success"]
        value: int

    class Failure(BaseModel):
        kind: Literal["failure"]
        reason: str

    class Result(BaseModel):
        outcome: Success | Failure = Field(discriminator="kind")

    schema = Result.model_json_schema()
    response_format = ResponsesLLM.schema_to_response_format(schema)
    outcome = response_format["json_schema"]["schema"]["properties"]["outcome"]

    assert "oneOf" not in outcome
    assert outcome["anyOf"] == schema["properties"]["outcome"]["oneOf"]


@pytest.mark.parametrize("llm_type", [OpenAILLM, ResponsesLLM])
def test_openai_response_format_uses_strict_schema_for_raw_structured_schema(
    llm_type: type[OpenAILLM] | type[ResponsesLLM],
) -> None:
    schema = {
        "type": "object",
        "properties": {
            "value": {"type": "string"},
            "context": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
                "default": None,
            },
        },
        "required": ["value"],
    }

    llm = llm_type(model="gpt-5-mini")
    response_format = llm.schema_to_response_format(schema)
    assert response_format == llm_type.schema_to_response_format(schema)
    strict_schema = response_format["json_schema"]["schema"]

    assert strict_schema["required"] == ["value", "context"]
    assert strict_schema["additionalProperties"] is False
    assert "default" not in strict_schema["properties"]["context"]
    assert schema["required"] == ["value"]


def test_should_strip_tool_schema_defaults_known_kimi_variants() -> None:
    assert should_strip_tool_schema_defaults(" KIMI25 ")
    assert should_strip_tool_schema_defaults("kimi26")
    assert should_strip_tool_schema_defaults("hf.moonshotai/Kimi-K2.5:fireworks-ai")
    assert should_strip_tool_schema_defaults("hf.moonshotai/Kimi-K2.6:novita")
    assert not should_strip_tool_schema_defaults("gpt-5-mini")


def test_adjust_schema_preserves_defaults_for_models_that_support_them() -> None:
    schema = {
        "type": "object",
        "properties": {
            "seed": {
                "description": "Seed for reproducible generation",
                "default": 42,
            }
        },
    }

    llm = OpenAILLM(Provider.OPENAI, model="gpt-5-mini")
    adjusted = llm.adjust_schema(schema, model_name="gpt-5-mini")

    seed_schema = adjusted["properties"]["seed"]
    assert seed_schema.get("default") == 42


def test_adjust_schema_strips_defaults_for_kimi25_variants() -> None:
    schema = {
        "type": "object",
        "properties": {
            "seed": {
                "description": "Seed for reproducible generation",
                "default": 42,
            }
        },
    }

    llm = OpenAILLM(Provider.OPENAI, model="kimi25")
    adjusted = llm.adjust_schema(schema, model_name="kimi25")

    seed_schema = adjusted["properties"]["seed"]
    assert "default" not in seed_schema
    assert seed_schema["type"] == "integer"


@pytest.mark.parametrize("llm_type", [OpenAILLM, ResponsesLLM])
def test_non_strict_response_format_preserves_schema_and_name(
    llm_type: type[OpenAILLM] | type[ResponsesLLM],
) -> None:
    schema = StructuredSample.model_json_schema()
    original = deepcopy(schema)

    response_format = llm_type.schema_to_response_format(schema, name="sample", strict=False)

    assert response_format["json_schema"] == {
        "name": "sample",
        "strict": False,
        "schema": original,
    }
    assert schema == original
