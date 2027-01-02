---
social:
  title: LLM Providers
  tagline: Configure providers, authentication, and model aliases for fast-agent.
  description: Configure providers, authentication, and model aliases for fast-agent.
  alt: fast-agent social card — LLM Providers
---

# LLM Providers

For each model provider, you can configure parameters either through environment variables or in your `fast-agent.yaml` file.

Run `fast-agent check` to see which provider keys come from the environment or
your configuration. The screenshot uses placeholder keys.

![The API Keys section of fast-agent check, listing providers and their environment, config, and masked active key statuses](check.png)

## Common Configuration Format

In your `fast-agent.yaml`:

```yaml
<provider>:
  api_key: "your_api_key" # Override with API_KEY env var
  base_url: "https://api.example.com" # Base URL for API calls
  default_headers: # Optional - custom headers for all API requests
    X-Custom-Header: "value"
```

The `default_headers` option is available for OpenAI-compatible providers (including Azure).

## Provider quick reference

| Provider | Config key | API key environment variable | Notes |
| --- | --- | --- | --- |
| OpenAI Responses | `responses` | `OPENAI_API_KEY` | Native Responses API, reasoning, web search, connectors, remote MCP |
| OpenAI Chat Completions | `openai` | `OPENAI_API_KEY` | OpenAI-compatible Chat Completions models |
| Codex Responses | `codexresponses` | `fast-agent auth provider login codex` or `CODEX_API_KEY` | Codex subscription-backed Responses models; no provider-managed MCP/connectors |
| [GitHub Copilot](providers/copilot/) | `copilot` | Native device login via `fast-agent auth provider login copilot` | Included in base install; stored provider credentials or `COPILOT_GITHUB_TOKEN`; direct Messages/Responses inference |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` or Anthropic SDK credentials | Claude Messages API, prompt caching, web tools |
| Google | `google` | `GOOGLE_API_KEY` | Native Gemini API |
| [Vertex AI](providers/vertex.md) | `google.vertex_ai` or `anthropic.vertex_ai` | Google Application Default Credentials | `google-vertex.*` for Gemini, `anthropic-vertex.*` for Claude |
| Azure OpenAI | `azure` | `AZURE_OPENAI_API_KEY` | Azure deployments and optional DefaultAzureCredential |
| Bedrock | `bedrock` | AWS credentials | Amazon Bedrock models |
| Groq | `groq` | `GROQ_API_KEY` | Additional provider; OpenAI-compatible hosted inference |
| xAI / Grok | `xai` | `XAI_API_KEY` | Grok models, reasoning, web search, and X Search |
| MetaAI | `metaai` | `META_AI_API_KEY` | Muse Spark Responses API models |
| [DeepSeek](providers/deepseek/) | `deepseek` | `DEEPSEEK_API_KEY` | Native stateless Responses API; V4 Flash, experimental Flash Vision, and V4 Pro |
| Z.ai | `zai` | `ZAI_API_KEY` | Native GLM Chat Completions API |
| Moonshot | `moonshot` | `MOONSHOT_API_KEY` | Native Kimi Chat Completions API |
| [Tencent Eval](providers/tencent-eval/) | `tencent-eval` | `TENCENT_EVAL_API_KEY` or `HY4_API_KEY` | Native Hy4-flash evaluation Chat Completions API (direct selection only; off model picker) |
| Aliyun | `aliyun` | `ALIYUN_API_KEY` | Additional provider; DashScope compatible-mode endpoint |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | Additional provider; routed upstream models |
| [Hugging Face](providers/huggingface.md#choosing-a-hub-identity) | `hf` or `huggingface` | `HF_PROFILE`, `HF_TOKEN` or Hub login | `--agent-profile` selects a saved OAuth identity for inference and HF MCP |
| Open Responses | `openresponses` | `OPENRESPONSES_API_KEY` | Additional provider; interoperable Open Responses endpoints |
| Generic | `generic` | `GENERIC_API_KEY` | Additional provider; local/self-hosted OpenAI-compatible endpoints |
| TensorZero | `tensorzero` | None | Additional provider; local TensorZero Gateway functions |

See [Additional Providers](providers/additional/) for the long-tail reference with config keys, API key names, default endpoints, model string examples, and provider-specific notes.

## Detailed provider guides

- [GitHub Copilot](providers/copilot/) for native device login, headless credentials, exact model IDs, and WebSockets.

- [OpenAI](providers/openai/) for Responses, Chat Completions, Codex Responses, web tools, connectors, and transport options.
- [Anthropic](providers/anthropic/) for Claude, prompt caching, reasoning, structured outputs, and Anthropic web tools.
- [Google](providers/google/) for native Gemini configuration and aliases.
- [Vertex AI](providers/vertex.md) for Google Cloud authentication, project selection, and troubleshooting.
- [Azure OpenAI](providers/azure/) for Azure deployments, authentication modes, and regional availability.
- [AWS Bedrock](providers/bedrock/) for Bedrock model IDs, AWS authentication, and capability caveats.
- [xAI / Grok](providers/xai/) for Grok models, reasoning, web search, and X Search.
- [MetaAI](providers/metaai/) for Muse Spark Responses API models.
- [DeepSeek](providers/deepseek/) for the native stateless Responses route, reasoning, tools, structured output, and web search.
- [Z.ai](providers/zai/) for native GLM models, reasoning streams, tools, and structured output.
- [Moonshot](providers/moonshot/) for native Kimi K3 reasoning, streaming, tools, structured output, and vision.
- [Tencent Eval](providers/tencent-eval/) for native `hy4-flash-dev` reasoning, streaming, tools, structured output, vision, and automatic prompt caching.
- [Hugging Face](providers/huggingface.md) for Hub identities, Inference Providers, MCP, sandboxes and Spaces. See also [Hugging Face models and aliases](huggingface-models.md).
- [Additional Providers](providers/additional/) for Groq, Aliyun, OpenRouter, Open Responses, TensorZero, and generic OpenAI-compatible endpoints.
