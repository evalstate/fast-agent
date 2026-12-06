---
social:
  title: Internal Models
  tagline: Use built-in model aliases and internal model definitions effectively.
  description: Use built-in model aliases and internal model definitions effectively.
  alt: fast-agent social card — Internal Models
---

**fast-agent** comes with internal models to aid development and testing: `passthrough`, `playback`, and `playback-strict`.

## Passthrough

By default, the `passthrough` model echos messages sent to it.

### Fixed Responses

By sending a `***FIXED_RESPONSE <message>` message, the model will return `<message>` to any request.

### Tool Calling

By sending a `***CALL_TOOL <tool_name> [<json>]` message, the model will call the specified MCP Tool, and return a string containing the results.

## Playback

The `playback` model replays the first conversation sent to it. A typical usage may look like this:

```markdown title="playback.txt"
---USER
Good morning!
---ASSISTANT
Hello
---USER
Generate some JSON
---ASSISTANT
{
   "city": "London",
   "temperature": 72
}
```

Load the file with `load_prompt`, or expose it from an external MCP prompt server. You can apply external MCP prompts programmatically with `apply_prompt` or with the `/prompts` command in the interactive shell.

JSON contents can be converted to structured outputs:

```python
from pathlib import Path

from fast_agent import Prompt, PromptMessageExtended, load_prompt
from pydantic import BaseModel


class Weather(BaseModel):
    city: str
    temperature: int


@fast.agent(name="playback", model="playback")

...

playback_messages: list[PromptMessageExtended] = load_prompt(Path("playback.txt"))
# Set up the Conversation
loaded = await agent.playback.generate(playback_messages)
assert loaded.first_text().startswith("HISTORY LOADED")

response: str = await agent.playback.send("Good morning!") # Returns Hello
temperature, _ = await agent.playback.structured([Prompt.user("Generate some JSON")], Weather)

```

When the `playback` runs out of messages, it returns `MESSAGES EXHAUSTED (list size [a]) ([b] overage)`.

List size is the total number of messages originally loaded, overage is the number of requests made after exhaustion.

### Strict playback

Use `model="playback-strict"` for regression tests where returning a recorded reply to the wrong prompt would hide a bug. Load the recording with `generate` just like `playback`.

For example, with the weather recording above, `await agent.playback.send("Good evening!")` raises `ModelConfigError` without advancing the recording, so a follow-up `await agent.playback.send("Good morning!")` still returns `"Hello"`.

Compared to ordinary `playback`:

- The recording must be one or more alternating user/assistant pairs, with a single plain-text block per user message and no tool calls or results.
- Each call checks only the single trailing user message sent to the model (exact match, including case and whitespace). Consecutive trailing user messages are rejected; earlier conversation history is not compared.
- Mismatches and exhausted recordings raise `ModelConfigError` instead of returning a reply. Mismatches do not consume the turn and do not include either prompt in the error.
- `structured` checks the input before parsing the recorded reply. Once the input matches, the turn is consumed even if output parsing fails.

Stick with ordinary `playback` when only reply order matters.
