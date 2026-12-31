---
title: Hugging Face models and aliases
description: Look up which model and provider an alias selects and check differences in input, reasoning and tool support.
social:
  title: Hugging Face models
  tagline: Look up the model, provider and settings behind an alias.
  alt: fast-agent social card — Hugging Face models and aliases
---

# Hugging Face models and aliases

Use the [alias table](#model-aliases) to see exactly what `--model` selects.
For sign-in and provider routing, see [Using Hugging Face](providers/huggingface.md).
For supported inputs and reasoning settings, compare the `hf` rows in the
[Models Reference](models_reference.md).

## Choosing between similar names

| If you need… | Use |
| --- | --- |
| Kimi through Hugging Face | `kimi` accepts text and images. For video, use [Moonshot directly](providers/moonshot.md#image-and-video-input) with its own credentials. |
| Kimi without reasoning | `kimi25instant` or `kimi26instant`. These select different models from `kimi`, not a faster setting on the same model. |
| GLM with images | `glm53flash` accepts images. `glm` and `glm53` take text only. `zaiglm` uses the [native Z.ai API](providers/zai.md), not HF. |
| DeepSeek Flash with reasoning disabled | `deepseek-hf?reasoning=off` disables reasoning. `deepseek41-hf` selects a different checkpoint that still reasons at its lowest effort. [Compare the routes](providers/deepseek.md#hugging-face-routes-are-separate). |
| Qwen3.8 with images or video | `qwen38-27b` has a multimodal profile. `qwen38` is text-only. Check that the serving provider accepts the input you need. |
| Muse Glimmer 1.5 | Use the [deployed checkpoint ID](providers/custom-endpoints.md#muse-glimmer-15). `glimmer` selects the original 30B model. |

## When a request behaves differently than expected

**A saved provider is no longer available.** If fast-agent suggests an
alias for a retired name, check its provider in the [table below](#model-aliases)
before updating your configuration. To allow automatic routing instead,
[use the full model ID without a suffix](providers/huggingface.md#choose-a-model).

**Reasoning consumes the output budget.** `max_tokens` can include reasoning
as well as the final answer. On DeepInfra, for example, `inkling` has a
65,536-token output limit, even with a larger context window. Try a lower
effort before increasing the limit. `ergo` always reasons and has no effort
control. See [reasoning exhaustion recovery](../ref/config_file.md#reasoning-exhaustion-recovery).

**A tool result is missing from structured output.** Some HF routes run tools
first, then ask for the structured answer in a separate request. If you need
several dependent tool calls, gather the results before asking for JSON.
For `glm53flash`, try `--no-ptc` to use direct calls. See
[tools with structured output](../guides/structured-outputs.md#using-tools-with-structured-outputs).

**Beam rejects a conversation or returns an empty answer.** Start a new
conversation with `beam` rather than reusing another model's history. Beam
requires reasoning on previous assistant turns. Remove custom stop sequences
if they cut off the reasoning before the answer.

## Model aliases

This table is generated from fast-agent's built-in presets. The `:provider`
suffix pins a backend and `?` introduces preset options. Quote model strings
containing `?` or `&` in your shell. A preset doesn't deploy a model or
guarantee [hosted availability](providers/huggingface.md#choose-a-model).

--8<-- "_generated/model_aliases_hf.md"
