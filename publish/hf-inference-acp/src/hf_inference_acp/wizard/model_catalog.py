"""Curated model catalog for the setup wizard."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CuratedModel:
    """A recommended model for the wizard."""

    id: str
    display_name: str
    description: str


def _get_model_string(alias: str) -> str:
    """Look up the full model string from the runtime preset catalog."""
    from fast_agent.llm.model_factory import ModelFactory

    return ModelFactory.get_runtime_presets().get(alias, alias)


# Curated list of recommended models for HuggingFace inference
CURATED_MODELS: list[CuratedModel] = [
    CuratedModel(
        id="glm",
        display_name="ZAI GLM 5.4",
        description="Text-only via Prime Intellect, with a 1M context and PTC enabled.",
    ),
    CuratedModel(
        id="kimi",
        display_name="Kimi K3.1 Pro",
        description="Kimi K3.1 Pro via Fireworks, with image input and reasoning. (default)",
    ),
    CuratedModel(
        id="deepseek-hf",
        display_name="DeepSeek V4.1 Flash",
        description="DeepSeek-V4.1-Flash-1214 via Fireworks, with a 1M token context window and image input.",
    ),
    CuratedModel(
        id="gpt-oss",
        display_name="OpenAI gpt-oss-120b",
        description="OpenAI's open-weight models designed for powerful reasoning, agentic tasks, and versatile developer use cases.",
    ),
    CuratedModel(
        id="kimi25",
        display_name="Kimi K2.5 (Thinking)",
        description="Kimi 2.5 thinking profile with curated defaults (temp=1.0, top_p=0.95).",
    ),
    CuratedModel(
        id="kimi25instant",
        display_name="Kimi K2.5 Instant",
        description="Kimi 2.5 instant profile with thinking disabled (temp=0.6, top_p=0.95).",
    ),
    CuratedModel(
        id="qwen35",
        display_name="Qwen 3.5 (Thinking)",
        description="Qwen3.5-397B-A17B tuned for thinking mode defaults (temp=0.6, top_p=0.95, top_k=20).",
    ),
    CuratedModel(
        id="qwen35instruct",
        display_name="Qwen 3.5 Instruct",
        description="Qwen3.5-397B-A17B tuned for instruct mode defaults (temp=0.7, top_p=0.8, top_k=20).",
    ),
]

# Special option for custom model entry
CUSTOM_MODEL_OPTION = CuratedModel(
    id="__custom__",
    display_name="Custom model...",
    description="Enter a model ID manually",
)


def get_all_model_options() -> list[CuratedModel]:
    """Get all model options including custom."""
    return CURATED_MODELS + [CUSTOM_MODEL_OPTION]


def build_model_selection_schema() -> dict:
    """Build JSON schema for model selection form."""
    options = []
    for model in CURATED_MODELS:
        options.append(
            {
                "const": model.id,
                "title": f"{model.display_name} - {model.description}",
            }
        )
    # Add custom option
    options.append(
        {
            "const": CUSTOM_MODEL_OPTION.id,
            "title": f"{CUSTOM_MODEL_OPTION.display_name} - {CUSTOM_MODEL_OPTION.description}",
        }
    )

    return {
        "type": "object",
        "title": "Select Default Model",
        "properties": {
            "model": {
                "type": "string",
                "title": "Choose your default inference model",
                "oneOf": options,
            }
        },
        "required": ["model"],
    }


def get_model_by_id(model_id: str) -> CuratedModel | None:
    """Find a curated model by its ID."""
    for model in CURATED_MODELS:
        if model.id == model_id:
            return model
    return None


def format_model_list_help() -> str:
    """Format the curated model list for display in /set-model help.

    Returns a markdown-formatted string showing available models and explaining
    the Hugging Face model format including provider routing.
    """
    lines: list[str] = []

    lines.extend(
        [
            "",
            "## Usage",
            "",
            "```",
            "/set-model <alias>",
            "/set-model <model-string>",
            "/set-model <org>/<model-name>   # looks up available providers",
            "```",
            "",
            "**Examples:**",
            "- `/set-model kimi` - Use Kimi K3.1 Pro",
            "- `/set-model glm` - Use GLM 5.4 via Prime Intellect",
            "- `/set-model kimi25instant` - Use Kimi 2.5 instant profile",
            "- `/set-model qwen35instruct` - Use Qwen 3.5 with instruct sampling profile",
            "- `/set-model deepseek-hf` - Use DeepSeek V4.1 Flash",
            "",
            "## Model String Format",
            "",
            "You can specify a full model string with optional provider routing:",
            "",
            "```",
            "hf.<org>/<model-name>:<provider>",
            "```",
            "",
            "- `hf.` prefix indicates Hugging Face Inference API",
            "- `<org>/<model-name>` is the Hugging Face model identifier",
            "- `:<provider>` routes to a specific inference provider",
            "",
            "**Find out more:** https://huggingface.co/docs/inference-providers/index",
            "",
        ]
    )

    lines.extend(
        [
            "## Aliased Models\n",
            "| Alias | Model String | Description |",
            "|-------|--------------|-------------|",
        ]
    )

    for model in CURATED_MODELS:
        model_string = _get_model_string(model.id)
        lines.append(f"| `{model.id}` | `{model_string}` | {model.description} |")

    return "\n".join(lines)
