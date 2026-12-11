# GPT-6.3 Astra on OpenAI Responses

These are follow-ups to the OpenAI Python SDK 3.67.0 upgrade, not enabled features.
Target API-key Responses first. Verify Codex OAuth support separately before
advertising any of these capabilities there.

- **[Persistent reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning) (beta).**
  Make the 24-hour deadline opt-in, include the hosted clock, and omit fixed
  reasoning effort. Preserve timing items in order across tool calls, compaction,
  and reconnects. Show the deadline and cost, and support cancellation.
- **[Audio uploads](https://developers.openai.com/api/docs/guides/audio-understanding).**
  Keep inline audio as the default. Offer Files API uploads with file ID reuse
  and explicit cleanup. Explain the 20-minute clip and 64 MiB decoded context
  limits. Require a sample rate for raw PCM.
- **[Audio prompt caching](https://developers.openai.com/api/docs/guides/audio-understanding#reuse-a-recording-with-prompt-caching).**
  Allow an explicit cache breakpoint after a recording and verify cache hits
  on follow-up questions.
- **[Video reads](https://developers.openai.com/api/docs/guides/tools-video-understanding).**
  Start with client-side reads from user-selected clips. Serve requested metadata,
  frames, and audio, and replay calls and results in order. Evaluate hosted reads
  separately for sessions without tools that require client handoff.
- **WebSocket audio buffering.** Explore push-to-talk input in the live TUI.
  Handle acknowledgements and connection-scoped, single-use buffers without
  losing or duplicating audio on reconnect.
