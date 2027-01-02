<!--
  GENERATED FILE — DO NOT EDIT.
  Source: generate_reference_docs.py
-->

| Model | Provider | Tokenizes | Structured Output | Reasoning | Verbosity | Built-in Web Tools |
| --- | --- | --- | --- | --- | --- | --- |
| `qwen-long` | `aliyun` | Text | `json` (schema) | — | — | — |
| `qwen-max` | `aliyun` | Text, Vision | `json` (object) | — | — | — |
| `qwen-plus` | `aliyun` | Text, Vision | `json` (object) | — | — | — |
| `qwen-turbo` | `aliyun` | Text, Vision | `json` (object) | — | — | — |
| `qwen3-max` | `aliyun` | Text | `json` (schema) | — | — | — |
| `qwen3.8-flash` | `aliyun` | Text, Vision, Video | `json` (schema) | toggle: `on`, `off`<br>Example: `qwen3.8-flash?reasoning=off` | — | — |
| `claude-3-5-haiku-20241022` | `anthropic` | Text, Vision, Document | `tool_use` | — | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-3-5-haiku-latest` | `anthropic` | Text, Vision, Document | `tool_use` | — | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-3-5-haiku` | `anthropic` | Text, Vision, Document | `tool_use` | — | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-haiku-4-5-20251001` | `anthropic` | Text, Vision, Document | `json` (schema) | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-haiku-4-5-20251001?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-opus-4-0` | `anthropic` | Text, Vision, Document | `tool_use` | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-opus-4-0?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-opus-4-1` | `anthropic` | Text, Vision, Document | `json` (schema) | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-opus-4-1?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-opus-4-20250514` | `anthropic` | Text, Vision, Document | `tool_use` | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-opus-4-20250514?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-opus-4-5` | `anthropic` | Text, Vision, Document | `json` (schema) | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-opus-4-5?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-sonnet-4-0` | `anthropic` | Text, Vision, Document | `tool_use` | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-sonnet-4-0?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-sonnet-4-20250514` | `anthropic` | Text, Vision, Document | `tool_use` | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-sonnet-4-20250514?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-sonnet-4-5-20250929` | `anthropic` | Text, Vision, Document | `json` (schema) | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-sonnet-4-5-20250929?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude-sonnet-4-5` | `anthropic` | Text, Vision, Document | `json` (schema) | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `claude-sonnet-4-5?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `claude` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `claude?reasoning=medium` | — | `web_search` (web_search_20260318)<br>`web_fetch` (web_fetch_20260318) |
| `fable51` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `fable51?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `fable5` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`<br>Example: `fable5?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `fable` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `fable?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `haiku45` | `anthropic` | Text, Vision, Document | `json` (schema) | budget: `low`, `medium`, `high`, `max`, `0`, `1024`, `16000`, `32000`, `off`<br>Example: `haiku45?reasoning=1024` | — | `web_search` (web_search_20250305)<br>`web_fetch` (web_fetch_20250910) |
| `haiku` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `haiku?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `opus46` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `max`, `off`<br>Example: `opus46?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `opus47` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `opus47?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `opus4` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `opus4?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `opus55` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `opus55?reasoning=medium` | — | `web_search` (web_search_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `opus5` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `opus5?reasoning=auto` | — | `web_search` (web_search_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `opus` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `opus?reasoning=medium` | — | `web_search` (web_search_20260318)<br>`web_fetch` (web_fetch_20260318) |
| `sonnet4` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `max`, `off`<br>Example: `sonnet4?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `sonnet55` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `sonnet55?reasoning=high` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `sonnet5` | `anthropic` | Text, Vision, Document | `json` (schema) | effort: `auto`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `sonnet5?reasoning=auto` | — | `web_search` (web_search_20260209)<br>`web_fetch` (web_fetch_20260209)<br>beta: `code-execution-web-tools-2026-02-09` |
| `astra62` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `astra62?reasoning=high` | `low`, `medium`, `high`<br>Example: `astra62?verbosity=low` | — |
| `astra6` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `astra6?reasoning=high` | `low`, `medium`, `high`<br>Example: `astra6?verbosity=low` | — |
| `astra` | `codexresponses` | Text, Vision, Document, Audio | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`, `max`, `persistent`<br>Example: `astra?reasoning=high` | `low`, `medium`, `high`<br>Example: `astra?verbosity=low` | — |
| `codexspark` | `codexresponses` | Text | `json` (schema) | — | — | — |
| `luna56` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `luna56?reasoning=high` | `low`, `medium`, `high`<br>Example: `luna56?verbosity=low` | — |
| `luna` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `luna?reasoning=high` | `low`, `medium`, `high`<br>Example: `luna?verbosity=low` | — |
| `sol56` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `sol56?reasoning=high` | `low`, `medium`, `high`<br>Example: `sol56?verbosity=low` | — |
| `sol61` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `sol61?reasoning=high` | `low`, `medium`, `high`<br>Example: `sol61?verbosity=low` | — |
| `sol6` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `sol6?reasoning=medium` | `low`, `medium`, `high`<br>Example: `sol6?verbosity=low` | — |
| `sol` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `sol?reasoning=high` | `low`, `medium`, `high`<br>Example: `sol?verbosity=low` | — |
| `terra56` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `terra56?reasoning=high` | `low`, `medium`, `high`<br>Example: `terra56?verbosity=low` | — |
| `terra` | `codexresponses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `terra?reasoning=high` | `low`, `medium`, `high`<br>Example: `terra?verbosity=low` | — |
| `deepseek-v4-flash-vision-exp` | `deepseek` | Text, Vision | `json` (schema) | effort: `none`, `low`, `high`, `max`, `off`<br>Example: `deepseek-v4-flash-vision-exp?reasoning=max` | — | — |
| `deepseek-v4-flash` | `deepseek` | Text, Vision | `json` (schema) | effort: `none`, `low`, `high`, `max`, `off`<br>Example: `deepseek-v4-flash?reasoning=max` | — | — |
| `deepseek` | `deepseek` | Text, Vision | `json` (schema) | effort: `none`, `low`, `high`, `max`, `off`<br>Example: `deepseek?reasoning=max` | — | — |
| `deepseekpro` | `deepseek` | Text | `json` (schema) | effort: `none`, `low`, `high`, `max`, `off`<br>Example: `deepseekpro?reasoning=max` | — | — |
| `passthrough` | `fast-agent` | Text | `json` (schema) | — | — | — |
| `playback` | `fast-agent` | Text | `json` (schema) | — | — | — |
| `silent` | `fast-agent` | Text | `json` (schema) | — | — | — |
| `slow` | `fast-agent` | Text | `json` (schema) | — | — | — |
| `argon` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `argon?reasoning=medium` | — | — |
| `carbon` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `carbon?reasoning=medium` | — | — |
| `gemini25` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `auto`, `minimal`, `low`, `medium`, `high`, `off`<br>Example: `gemini25?reasoning=auto` | — | — |
| `gemini25pro` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `auto`, `minimal`, `low`, `medium`, `high`, `off`<br>Example: `gemini25pro?reasoning=auto` | — | — |
| `gemini2` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | — | — | — |
| `gemini3.1` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gemini3.1?reasoning=medium` | — | — |
| `gemini3.1flashlite` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gemini3.1flashlite?reasoning=medium` | — | — |
| `gemini35` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gemini35?reasoning=medium` | — | — |
| `gemini37` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `gemini37?reasoning=medium` | — | — |
| `gemini38` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `gemini38?reasoning=medium` | — | — |
| `gemini3` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gemini3?reasoning=medium` | — | — |
| `gemini3flash` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gemini3flash?reasoning=medium` | — | — |
| `gemini` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `gemini?reasoning=high` | — | — |
| `hydrogen` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `hydrogen?reasoning=high` | — | — |
| `neon` | `google` | Text, Vision, Document, Audio, Video | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `neon?reasoning=high` | — | — |
| `qwen3-32b` | `groq` | Text | `json` (object) | — | — | — |
| `qwen3.6-27b` | `groq` | Text, Vision | `json` (object) | toggle: `on`, `off`<br>Example: `qwen3.6-27b?reasoning=off` | — | — |
| `Kimi K3 (fireworks-ai)` | `hf` | Text, Vision | `json` (schema) | effort: `low`, `high`, `max`<br>Example: `Kimi K3 (fireworks-ai)?reasoning=max` | — | — |
| `beam` | `hf` | Text | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `beam?reasoning=max` | — | — |
| `cascade3` | `hf` | Text | — | toggle: `on`, `off`<br>Example: `cascade3?reasoning=off` | — | — |
| `deepseek-ai/deepseek-v3.1` | `hf` | Text | `json` (schema) | — | — | — |
| `deepseek-ai/deepseek-v3.2` | `hf` | Text | `json` (schema) | — | — | — |
| `deepseek-ai/deepseek-v4-flash-0731` | `hf` | Text | `json` (schema) | effort: `none`, `low`, `high`, `max`, `off`<br>Example: `deepseek-ai/deepseek-v4-flash-0731?reasoning=max` | — | — |
| `deepseek-ai/deepseek-v4-pro` | `hf` | Text | `json` (schema) | — | — | — |
| `deepseek-ai/deepseek-v4.1-flash-1017` | `hf` | Text, Vision | `json` (schema) | effort: `none`, `low`, `high`, `max`, `off`<br>Example: `deepseek-ai/deepseek-v4.1-flash-1017?reasoning=max` | — | — |
| `deepseek-hf` | `hf` | Text, Vision | `json` (schema) | effort: `none`, `low`, `high`, `max`, `off`<br>Example: `deepseek-hf?reasoning=max` | — | — |
| `deepseek41-hf` | `hf` | Text, Vision | `json` (schema) | effort: `low`, `high`, `max`<br>Example: `deepseek41-hf?reasoning=max` | — | — |
| `ergo` | `hf` | Text | `json` (schema) | — | — | — |
| `glimmer` | `hf` | Text, Vision | — | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `glimmer?reasoning=high` | — | — |
| `glm52` | `hf` | Text | `json` (object) | effort: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `glm52?reasoning=max` | — | — |
| `glm53` | `hf` | Text | `json` (object) | effort: `low`, `high`, `max`<br>Example: `glm53?reasoning=max` | — | — |
| `glm53flash` | `hf` | Text, Vision | `json` (object) | effort: `low`, `high`, `max`<br>Example: `glm53flash?reasoning=max` | — | — |
| `glm5` | `hf` | Text | `json` (schema) | toggle: `on`, `off`<br>Example: `glm5?reasoning=off` | — | — |
| `glm` | `hf` | Text | `json` (schema) | effort: `low`, `high`, `max`<br>Example: `glm?reasoning=max` | — | — |
| `gpt-oss-20b` | `hf` | Text | `json` (schema) | — | — | — |
| `gpt-oss` | `hf` | Text | `json` (schema) | — | — | — |
| `hf.google/gemma-4-26b-a4b-it` | `hf` | Text, Vision | `json` (schema) | toggle: `on`, `off`<br>Example: `hf.google/gemma-4-26b-a4b-it?reasoning=off` | — | — |
| `hf.google/gemma-4-31b-it` | `hf` | Text, Vision | `json` (schema) | toggle: `on`, `off`<br>Example: `hf.google/gemma-4-31b-it?reasoning=off` | — | — |
| `hf.minimaxai/minimax-m2.1` | `hf` | Text | `json` (schema) | — | — | — |
| `hf.minimaxai/minimax-m2.7` | `hf` | Text | `json` (schema) | — | — | — |
| `hf.minimaxai/minimax-m2` | `hf` | Text | `json` (schema) | — | — | — |
| `hf.minimaxai/minimax-m3` | `hf` | Text, Vision | `json` (schema) | — | — | — |
| `hf.qwen/qwen3-next-80b-a3b-instruct` | `hf` | Text | `json` (schema) | — | — | — |
| `hf.zai-org/glm-4.6` | `hf` | Text | `json` (schema) | — | — | — |
| `hf.zai-org/glm-4.7` | `hf` | Text | `json` (schema) | toggle: `on`, `off`<br>Example: `hf.zai-org/glm-4.7?reasoning=off` | — | — |
| `hf.zai-org/glm-5.1` | `hf` | Text | `json` (schema) | toggle: `on`, `off`<br>Example: `hf.zai-org/glm-5.1?reasoning=off` | — | — |
| `hy4-flash` | `hf` | Text, Vision | `json` (schema) | effort: `none`, `high`, `off`<br>Example: `hy4-flash?reasoning=high` | — | — |
| `hy4.1-flash` | `hf` | Text, Vision | `json` (schema) | effort: `none`, `high`, `off`<br>Example: `hy4.1-flash?reasoning=high` | — | — |
| `hy4` | `hf` | Text, Vision | `json` (schema) | effort: `none`, `high`, `off`<br>Example: `hy4?reasoning=high` | — | — |
| `inkling` | `hf` | Text, Vision | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `inkling?reasoning=high` | — | — |
| `kimi25` | `hf` | Text, Vision | `json` (schema) | toggle: `on`, `off`<br>Example: `kimi25?reasoning=off` | — | — |
| `kimi26` | `hf` | Text, Vision | `json` (schema) | toggle: `on`, `off`<br>Example: `kimi26?reasoning=off` | — | — |
| `kimi` | `hf` | Text, Vision | `json` (schema) | effort: `low`, `high`, `max`<br>Example: `kimi?reasoning=max` | — | — |
| `meta-models/muse-glimmer-1.5-30b-nvfp4` | `hf` | Text, Vision, Video | — | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `meta-models/muse-glimmer-1.5-30b-nvfp4?reasoning=xhigh` | — | — |
| `meta-models/muse-glimmer-1.5-30b` | `hf` | Text, Vision, Video | — | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `meta-models/muse-glimmer-1.5-30b?reasoning=xhigh` | — | — |
| `minimax2.5` | `hf` | Text | `json` (schema) | — | — | — |
| `mistralai/nemochonk-nano-95b-a7b-preview` | `hf` | Text, Vision | `json` (schema) | effort: `low`, `high`, `max`<br>Example: `mistralai/nemochonk-nano-95b-a7b-preview?reasoning=low` | — | — |
| `moonshotai/kimi-k2-instruct-0905` | `hf` | Text | `json` (schema) | — | — | — |
| `moonshotai/kimi-k2-thinking` | `hf` | Text | `json` (schema) | — | — | — |
| `moonshotai/kimi-k2.7-code` | `hf` | Text, Vision | `json` (schema) | — | — | — |
| `moonshotai/kimi-k2` | `hf` | Text | `json` (schema) | — | — | — |
| `qwen/qwen4-35b-a3b-fp8` | `hf` | Text, Vision, Video | `json` (object) | effort: `low`, `high`, `xhigh`, `off`<br>Example: `qwen/qwen4-35b-a3b-fp8?reasoning=high` | — | — |
| `qwen/qwen4-35b-a3b` | `hf` | Text, Vision, Video | `json` (object) | effort: `low`, `high`, `xhigh`, `off`<br>Example: `qwen/qwen4-35b-a3b?reasoning=high` | — | — |
| `qwen35` | `hf` | Text, Vision | `json` (object) | toggle: `on`, `off`<br>Example: `qwen35?reasoning=off` | — | — |
| `qwen36` | `hf` | Text | — | toggle: `on`, `off`<br>Example: `qwen36?reasoning=off` | — | — |
| `qwen38-27b` | `hf` | Text, Vision, Video | `json` (object) | effort: `low`, `medium`, `xhigh`, `off`<br>Example: `qwen38-27b?reasoning=medium` | — | — |
| `qwen38` | `hf` | Text | `json` (object) | effort: `low`, `medium`, `xhigh`, `off`<br>Example: `qwen38?reasoning=medium` | — | — |
| `thinkingmachines/inkling-2-mini` | `hf` | Text, Vision | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`, `max`<br>Example: `thinkingmachines/inkling-2-mini?reasoning=high` | — | — |
| `Muse Spark 1.1` | `metaai` | Text, Vision, Document, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `Muse Spark 1.1?reasoning=medium` | — | — |
| `Muse Spark 1.2 (Contributor)` | `metaai` | Text, Vision, Document, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `Muse Spark 1.2 (Contributor)?reasoning=medium` | — | — |
| `Muse Spark 1.2` | `metaai` | Text, Vision, Document, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `Muse Spark 1.2?reasoning=medium` | — | — |
| `muse` | `metaai` | Text, Vision, Document, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `muse?reasoning=medium` | — | — |
| `musecontrib` | `metaai` | Text, Vision, Document, Video | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `musecontrib?reasoning=medium` | — | — |
| `kimik31` | `moonshot` | Text, Vision, Video | `json` (schema) | effort: `low`, `high`, `max`<br>Example: `kimik31?reasoning=max` | — | — |
| `kimik3` | `moonshot` | Text, Vision, Video | `json` (schema) | effort: `low`, `high`, `max`<br>Example: `kimik3?reasoning=max` | — | — |
| `gpt-4.1-2025-04-14` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4.1-mini-2025-04-14` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4.1-mini` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4.1-nano-2025-04-14` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4.1-nano` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4.1` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4o-2024-11-20` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4o-mini-2024-07-18` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4o-mini` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-4o` | `openai` | Text, Vision, Document | `json` (schema) | — | — | — |
| `chatgpt` | `responses` | Text, Vision, Document | `json` (schema) | — | — | — |
| `codex` | `responses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `codex?reasoning=medium` | `low`, `medium`, `high`<br>Example: `codex?verbosity=low` | — |
| `gpt-5-mini` | `responses` | Text, Vision, Document | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gpt-5-mini?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt-5-mini?verbosity=low` | — |
| `gpt-5-nano-2025-08-07` | `responses` | Text, Vision, Document | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gpt-5-nano-2025-08-07?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt-5-nano-2025-08-07?verbosity=low` | — |
| `gpt-5-nano` | `responses` | Text, Vision, Document | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gpt-5-nano?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt-5-nano?verbosity=low` | — |
| `gpt-5.3-chat-latest` | `responses` | Text, Vision, Document | `json` (schema) | — | — | — |
| `gpt-5` | `responses` | Text, Vision, Document | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`<br>Example: `gpt-5?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt-5?verbosity=low` | — |
| `gpt51` | `responses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `off`<br>Example: `gpt51?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt51?verbosity=low` | — |
| `gpt52` | `responses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `off`<br>Example: `gpt52?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt52?verbosity=low` | — |
| `gpt54-mini` | `responses` | Text, Vision | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `off`<br>Example: `gpt54-mini?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt54-mini?verbosity=low` | — |
| `gpt54-nano` | `responses` | Text, Vision | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `off`<br>Example: `gpt54-nano?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt54-nano?verbosity=low` | — |
| `gpt54` | `responses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `off`<br>Example: `gpt54?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt54?verbosity=low` | — |
| `gpt55` | `responses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `off`<br>Example: `gpt55?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt55?verbosity=low` | — |
| `gpt56` | `responses` | Text, Vision, Document | `json` (schema) | effort: `none`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `gpt56?reasoning=high` | `low`, `medium`, `high`<br>Example: `gpt56?verbosity=low` | — |
| `gpt63astra` | `responses` | Text, Vision, Document, Audio | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`, `max`, `persistent`<br>Example: `gpt63astra?reasoning=medium` | `low`, `medium`, `high`<br>Example: `gpt63astra?verbosity=low` | — |
| `o1-2024-12-17` | `responses` | Text, Vision | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `o1-2024-12-17?reasoning=medium` | — | — |
| `o1-mini` | `responses` | Text, Vision | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `o1-mini?reasoning=medium` | — | — |
| `o1-preview` | `responses` | Text, Vision | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `o1-preview?reasoning=medium` | — | — |
| `o1` | `responses` | Text, Vision | `json` (schema) | effort: `minimal`, `low`, `medium`, `high`, `xhigh`<br>Example: `o1?reasoning=medium` | — | — |
| `o3-2025-04-16` | `responses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `o3-2025-04-16?reasoning=medium` | — | — |
| `o3-mini-2025-01-31` | `responses` | Text | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `o3-mini-2025-01-31?reasoning=medium` | — | — |
| `o3-mini` | `responses` | Text | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `o3-mini?reasoning=medium` | — | — |
| `o3` | `responses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `o3?reasoning=medium` | — | — |
| `o4-mini-2025-04-16` | `responses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `o4-mini-2025-04-16?reasoning=medium` | — | — |
| `o4-mini` | `responses` | Text, Vision, Document | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `o4-mini?reasoning=medium` | — | — |
| `responses.o3-pro` | `responses` | Text | `json` (schema) | — | — | — |
| `hy4-flash-dev` | `tencent-eval` | Text, Vision | `json` (schema) | effort: `none`, `high`, `off`<br>Example: `hy4-flash-dev?reasoning=high` | — | — |
| `grok43` | `xai` | Text, Vision | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `grok43?reasoning=high` | — | — |
| `grok45` | `xai` | Text, Vision | `json` (schema) | effort: `low`, `medium`, `high`<br>Example: `grok45?reasoning=high` | — | — |
| `grok46` | `xai` | Text, Vision | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `grok46?reasoning=high` | — | — |
| `grok` | `xai` | Text, Vision | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `grok?reasoning=high` | — | — |
| `grokfast` | `xai` | Text, Vision | `json` (schema) | effort: `low`, `medium`, `high`, `xhigh`<br>Example: `grokfast?reasoning=high` | — | — |
| `zaiglm52` | `zai` | Text | `json` (object) | effort: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, `off`<br>Example: `zaiglm52?reasoning=max` | — | — |
| `zaiglm53flash` | `zai` | Text, Vision, Document, Video | `json` (object) | effort: `low`, `high`, `max`<br>Example: `zaiglm53flash?reasoning=max` | — | — |
| `zaiglm` | `zai` | Text | `json` (object) | effort: `low`, `high`, `max`<br>Example: `zaiglm?reasoning=max` | — | — |
