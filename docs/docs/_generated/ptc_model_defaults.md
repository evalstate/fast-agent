<!-- GENERATED FILE — DO NOT EDIT. Source: ModelParameters.ptc_enabled -->

PTC defaults to **on** in supported local POSIX environments, including for models not in the catalog. These model IDs and their aliases default to **direct tools**:

- `gpt-6-sol`
- `passthrough`
- `playback`
- `silent`
- `slow`

Provider-specific defaults override the list above:

- `openai.gpt-6.3-astra`: **off**

Unsupported environments fall back to direct tools unless you explicitly enable PTC, in which case fast-agent reports a configuration error.
