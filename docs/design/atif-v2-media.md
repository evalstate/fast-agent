# ATIF v2 media capture in fast-agent

**Implementation notes · 21 December 2026 · ATIF v2.0, fast-agent media extension v1.**

The writer and scanner support the sibling blob layout. Benchmark release
packaging requires a separate integration with the dependency checker. This is not a new specification or a deployed cohort.
The [recording guide](../docs/guides/atif.md#record-a-new-run) describes user
behaviour. The design below also describes rollout gates and coverage goals;
not every provider or remote collection path has been verified.

A trace should answer three questions independently: **what entered the
conversation, what changed before attachment, and what did each model attempt
prepare or send?** A saved image, a preview and a later resized input can all
have different bytes. Reconstructing the last one from the first is unreliable.

Use [ATIF v2.0](https://github.com/harbor-framework/atif/blob/python-v2.0.0/spec/v2.0/SPEC.md)
as published and `atif[pydantic]==2.0.0`. Extend the existing
[fast-agent capture contract](../docs/guides/atif.md#check-what-happened-to-an-image).
No change to model inputs, token accounting, rewards or v1 export is required
to observe these facts. Fixes to actual provider behaviour are separate changes.

## Decisions

1. Use native ATIF for actual messages and action results. Use `ai.fast-agent`
   extensions for provenance, staged attachments and per-attempt decisions.
2. Identify **occurrences** separately from **bytes**. Repeated images consume
   repeated prompt slots even if a single stored file serves them all.
3. Preserve source history. A request-specific omission is not trace redaction
   or history compaction. A prepared request is not proof of provider acceptance.
4. **One storage rule, no media-mode flag:** store retained bytes in a
   trial-local sibling blob tree. Observations describe changes without
   archiving a copy at each step. Keep existing inline traces readable.
   Gate writer migration on collectors being able to carry and verify blobs.

## Baseline before these changes

- `src/fast_agent/trace/mapping.py` projects ordered inline data URIs but lacks
  digest and size on native parts. Binary `EmbeddedResource` is always a
  document. `agents/llm_decorator.py` does not classify direct `AudioContent`
  separately. Some converters drop audio or substitute text.
- `tools/attach_media.py` re-saves PNGs even if the MIME type stays the same.
  A probe changed a PNG from 93 to 69 bytes with no conversion flag.
  The local and environment filesystem runtimes queue only the prepared block.
  `agents/tool_runner.py` sees batch call IDs, not the producing action per block.
- `llm/fastagent_llm.py` records provider `model.input_transform` and
  `input_images`; `agents/mcp_agent.py` records tool-result preparation and
  `agents/llm_decorator.py` records capability removals as counts only.
  Provider reporting can miss unchanged
  attempts, uploads, post-fit conversions and changes in slot count. In the
  image-count investigation, five
  occurrences with just two distinct digests exceeded a four-image limit.
- `trace/writer.py` validates both streams. With the installed SDK's 16 MiB
  default line limit, a real `Journal.finish()` probe using uncompressed PNG
  images gave these results (bytes before base64):

  | Agent content | Largest event line (approx.) | Final publication |
  | --- | ---: | --- |
  | One 6,294,550-byte PNG | 8.0 MiB | OK |
  | One 12,589,062-byte PNG | 16.0 MiB + 8 KiB | Event validation failed |
  | Two 6,294,550-byte PNGs in separate slices of one response | 8.0 MiB | Folded step validation failed |

  This is an inline-content failure, not a claim that a historical hash-only
  `tool_media` record contains a 20 MiB attachment. A per-image limit alone
  cannot fix it.

## 1. Ingress and ownership

| Boundary | Native evidence | Additional evidence |
| --- | --- | --- |
| Paste, file mention, prompt or API input | Ordered user `Step.content` | Origin and first observable representation. For clipboard pixels this may be the captured PNG, not the original file. |
| Direct model output | Ordered agent `Step.content` | Preserve interleaving where known; do not invent a tool call. Capture provider bytes before a converter discards them, if exposed. |
| MCP or local tool result | Actual `Action.output`, including text, media and structured data | Keep MCP provenance. A hook-edited view is a separate observation, not another receipt. |
| `attach_media` local, environment or nested programmatic tool call (PTC) | Actual staging receipt, normally text | `tool_media` identifies the prepared blocks. The synthetic continuation is not a human turn or a second tool result. Retain existing nested `action.received` representation where no native action exists. |
| Image generation tool | Actual returned preview and/or text/data | Link saved original to preview at generation time. A display-only preview is not model input. An optional `canonical.generate_media` describes a real generation action, not a paste. |

Use one trace-only descriptor builder in `trace/mapping.py`. Normalize and
validate MIME; use `image`, `audio`, `video` by binary MIME prefix and
`document` otherwise (including PDF) for binary embedded resources. Typed
`ImageContent` and `AudioContent` require matching MIME families; inconsistent
or invalid media is omitted with a local modification marker. Preserve ordinary text as text. For
available bytes compute `source.digest = urn:sha256:<64 lowercase hex>` and
`source.size_bytes` over the exact decoded payload, not the base64, URL,
compressed archive, rendered pixels or a later reread of a path. `source`
requires `media_type` and at least one of `digest` or `uri`. Put extra fields
on the **part**, not on `MediaSource`. Example shape using the digest of the
three illustrative bytes `abc`:

```json
{
  "type": "document",
  "source": {
    "media_type": "application/octet-stream",
    "digest": "urn:sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    "uri": "blobs/sha256/ba/ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    "size_bytes": 3
  },
  "extensions": {
    "ai.fast-agent": {
      "version": 1,
      "media_version": 1,
      "occurrence_id": "m01",
      "origin": "mcp",
      "retention": "blob"
    }
  }
}
```

- Assign an opaque, session-unique `occurrence_id` per introduced block, not
  per digest, filename or provider call ID. Keep it through history, copies,
  staging and retries. A distinct preview or new introduction gets a new ID
  and optional `parent_occurrence_id`. An in-place representation change
  retains the occurrence ID and records both byte identities.
- Carry trace metadata separately from provider-visible blocks, using a
  parallel ordered mapping through conversion. Bind action ID and ordinal
  **in the producing scope before queuing**, including parallel and nested
  calls. Reference session, trajectory and scoped action ID, not a batch
  `call_ids` guess. Capture pre-trace paste facts at conversion if available;
  otherwise mark the first observable representation. No extra hashing or
  I/O when tracing is off. Cache immutable descriptors within a run only.
- Never fetch a link for tracing or hash its URL as content. If a safe source
  cannot be emitted (private link, malformed base64 or withheld content),
  omit the part and record the omission on the owning array as below. A
  reference-only observation may say `source_kind: url` without a URL or
  invented digest. Do not assume all MCP `data` fields are media.

## 2. Represent changes without changing history

Use the existing standalone extension envelope, not `TrajectoryEvent.extensions`
(which does not survive consolidation). Keep `namespace: ai.fast-agent`, current
`version: 1` fields, legacy bare-hex `sha256` and summary counters for existing
readers. Declare `session.extensions["ai.fast-agent"].media_version: 1` on
every session patch and repeat `media_version: 1` in the media extensions.
Pin this expectation in the benchmark receipt, not an untrusted trace alone.
`extensions` entries (by namespace) and `modified_fields` entries (by local
field key) replace rather than recursively merge: emit complete values and
cumulative omission counts. Do not attach metadata to unrelated text.

**Attachment or preview.** Extend each staged `tool_media.media[]` entry with
`occurrence_id`, producing `action_id`, ordinal, `source` (prepared), and
optional ordered `transforms[]`. For native media put equivalent provenance
on the part or reference a standalone `media.transform` record by occurrence.
Each operation has `stage`, `operation`, `reason`, `before` and `after`.
The latter contain a source-shaped descriptor plus optional dimensions beside
the source. Record actual and declared MIME separately when they differ.
Measure byte changes, not just MIME: same-format re-encoding, resizing,
transcoding, orientation changes and preview creation are distinct. Do not
guess an operation that was not observed. Rejected attachment attempts have
a reason but no staged output. Never silently add private originals to the
journal. Capture provenance before metadata is discarded in `tools/attach_media.py`,
`ui/prompt/` and `tools/image_gen.py`.

**Model input.** Extend `model.input_transform`, preserving existing
`tool_result`, `capability` and `provider` stages. Link pre-attempt filters
to the logical request when it is created; do not log speculative sanitization.
Emit a provider summary for every media-bearing attempt including unchanged,
all-removed and rejected attempts. Keep the same `request_id` for retries and
a distinct `attempt` and `response_id` for each recorded inference attempt;
join to `step.metrics.response_id`. Do not manufacture an inference for
preparation failures or unobserved transport retries.

| Attempt field | Meaning |
| --- | --- |
| `coverage` | `complete`, `partial` or `unknown`. Missing old reports do **not** mean unchanged. |
| `decisions[]` | Input order, with occurrence ID, original slot, optional final wire slot, action, reason, before/after descriptors and observed limits. Omitted items have no output media. |
| `delivery` | Inline, URL or file reference, or prior context reused. Record upload input before URL substitution, not signed URLs or provider handles. |
| `phase` | Prepared or observed at dispatch. Record outcomes separately from preparation. A transport error can leave receipt unknown. |
| Existing image counts | Logical retained images can exceed transmitted `wire_images` for stateful WebSocket suffixes. Fit bytes are not necessarily HTTP body bytes. |

Keep operation order through converter substitutions, upload, fallback, fitting
and resend. A text placeholder is not an image. Report its presence and
position. If conversion reorders, splits or drops content, carry the mapping
explicitly or report `partial` with `uncorrelated` slots rather than zipping
survivors or matching by digest. Record final bytes at the last observable
boundary, including Copilot resizing and Responses file uploads. Generalize
the observation code in `llm/provider/{request_images,image_observations}.py`;
do not change fitting policy to make a trace easier to produce.

**Example:** two staged copies `m17` and `m18` share digest A. Attempt 1
prepares both and receives HTTP 413. Attempt 2 omits `m17` for request size
and resizes `m18` to digest B. The receipt, A and both introductions remain
unchanged. The trace records two occurrences of A and one derivation of B,
not three archived files. Both staged `attach_media` occurrences reference
one blob for A. The provider-specific resize to B is a descriptor, not a
second archived file. Historical digest-only inputs have no `uri`.

**Recorder omission is different.** If the recorder strips a native media
part, remove it and set `Step.modified_fields.content` or
`Action.modified_fields.output`, e.g. `{"redactions":[{"strategy":"omitted","reason":"policy","count":1}]}`.
No array-index paths. A retained digest-only part is still a valid source,
not a dropped array element. Do not use text `truncation.blob` for media.
A provider-only omission, resize or placeholder does not alter these fields.
Use native compaction for actual changes to active history, not request fitting.

## 3. Retention and publication

### One rule for new traces

Do not expose `metadata` / `inline` / `blobs` profiles. Decide **what** the
trace is entitled to retain at each boundary. There is one answer to
**where** retained binary bytes go: a file next to the trace, referenced by
digest, size and relative URI. JSONL remains inspectable by itself; viewing
a retained asset requires its blob. A text-only run creates no blob directory.

| Fact | Proposed default | What a reviewer can do |
| --- | --- | --- |
| Native user/assistant media or media actually returned in an action | Store the exact part bytes once, including a preview if that was the actual result | Open it and verify it against `source.digest` |
| Staged `attach_media` continuation, including PTC | Store the prepared binary once, after batch exclusions; identify each occurrence and producing action | Open the attachment from the v2 evidence without v1. Links remain descriptors. |
| Pre-conversion originals, saved generation artifacts, display-only previews, provider-specific variants | Record permitted before/after descriptors, not extra payloads | Audit changes, not reconstruct bytes from a digest |
| Excluded or unsafe content | No bytes, link or digest; mark removed native parts on the owner | See that evidence was withheld, not recover it |

An observation matching a retained digest does not authorize another copy.
Preserve the distinction between `retention: blob` and `retention: digest_only`
on each reference, not as a user setting. Only registered prepared binary
attachments can become staged blobs. Arbitrary pending blocks, links and
transform descriptors do not own bytes. Review the prepared bytes even when
a later provider request drops the attachment.

Apply exclusions before hashing, offloading or writing either stream. A
digest itself can identify sensitive material. Respect excluded error
results, including nested calls. Keep diagnostic hook snapshots descriptor-only.
Review tool arguments, structured data, text and v1 separately: media handling
does not sanitize them. Never publish an unreviewed file just because it is in
the blob directory.

### Size and compatibility

Do not use a size threshold to decide whether evidence survives. Move retained
binary bytes out **before** journal serialization, not in a post-consolidation
rewrite: many individually small records can fold into one oversized step.
References remain identical in both streams. Continue validating actual line,
document and total sizes. Excess non-media or descriptor data can still exceed
limits; fail publication explicitly and keep the private journal, rather than
truncating silently or increasing reader limits.

The development writer now externalizes retained payloads. Previously pinned
writers still emit inline media. Before changing benchmark pins, verify
download filters and remote collection with a new paired trial, and require
the expected media version in its receipt. Keep historical `data:` sources
readable without rewriting old evidence. Never release a JSONL with missing
dependencies. A portable single-file
export, if needed, is a packaging feature, not a capture mode.

### Where the assets live

```text
<trial>/agent/
  trajectory.json                  # legacy v1 accounting
  trajectory.atif-e.jsonl          # private journal
  trajectory.atif.jsonl            # v2 consolidated evidence
  blobs/sha256/ba/ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
```

The example URI is `blobs/sha256/ba/ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad`.
Resolve against the JSONL parent, never the working directory. A benchmark
trial has its own `agent/` root. Elsewhere the CLI does not enforce a
dedicated directory: traces in the same directory share the store.
`trace/writer.py:child_output` places siblings in `<stem>.children/`, so they
share `<stem>.children/blobs/`, separate from their parent. Concurrent writers
must safely converge on identical bytes; a losing writer verifies the winner.
`source.filename` may preserve an input basename per occurrence. It is not a
locator, deduplication key or format hint: fitting and conversion can change
the format. Never delete blobs based on just one trace's references. No `../`, absolute
paths, remote fetches or implicit dependency on a central service. An optional
future `.atif.tar.zst` would put `atif.jsonl` first and the same tree at archive
root; the pinned Python SDK does not read that archive directly.

### Verification and collection

Define one allowlist of binary media sources for the new writer and
`bench-run` release walker. In consolidated records visit only:

- `step.content[].source` and `step.actions[].output[].source`;
- `extension.data.output[].source` for `namespace: ai.fast-agent`,
  `data.kind: action.received`, `data.media_version: 1`. These nested tool
  receipts are **actual results**, not diagnostic snapshots. Apply precisely
  the native output rules for exclusions, storage and verification;
- `extension.data.media[].source` for `namespace: ai.fast-agent`,
  `data.kind: tool_media`, `version: 1`, `media_version: 1` with
  `origin: attach_media`, `source_kind: inline` and `retention: blob`.

For journal verification include `event.step` equivalents and
`event.action.output[].source` plus the same standalone extensions. Other
fast-agent media observations in this version are descriptor-only, never
paths. Do not scrape arbitrary JSON or tool data for URIs. Require a supported
media contract version for new releases; fail closed on unsupported media
versions rather than silently skipping their dependencies. Use the same
positive and negative fixtures at both ends.

1. Create private directories and publish immutable files without clobbering,
   **before** journal references. Verify existing bytes on reuse. On failure,
   fail publication; no invented URI or silent downgrade to a digest.
2. Validate events, consolidate and validate the final JSONL with the SDK.
   Separately verify decoded inline bytes and every retained blob reference,
   including extension descriptors: digest, size, exact path derived from the
   digest, safe regular files, no traversal, symlinks or hard links. Bound reads.
   SDK validation alone accepted both missing files and mismatched data URIs
   in local probes. Publish the final JSONL atomically only after checks pass.
3. In Harbor and Pier verify mounted and downloaded log paths and filters.
   For `~/source/bench-run`, update `release.py` and `evidence.py` before
   switching writers: include only verified files reachable from the released
   JSONL, with reviewed path/size/hash in manifest and ZIP index. Recheck on
   bundle and regrade, including replacement trials. Copy relative paths
   intact. No journal, orphan files, entire log tree or unreviewed originals.
4. The public Harbor PR #2365 revision `259236f66` is v1-only; the local
   benchmark integration uses paired v1/v2. Preserve session identity,
   accounting and native files. Compare common image/audio occurrences by
   ordered decoded digest where available, not filename or equal step counts.
   V1 does not have native document parts. Pin a new cohort for policy changes.

## 4. Test matrix and rollout

Test each boundary once with representative variants, not every combination
of source × format × provider. Use generated local bytes, mock
transports, real journal consolidation and an independent expected digest.

| Group | Cases | Oracle |
| --- | --- | --- |
| A · ingress | Mixed text/image/audio/PDF/video, direct vs embedded, repeated bytes, link, malformed, excluded error | Correct owner, order and type, independent IDs, decoded digest and size, omission counts, no secret leakage |
| B · attachment | PNG→PNG, unsupported format→PNG, paste, saved image vs preview, parallel local/environment/PTC calls | Before/after bytes and reason, producing action, no fabricated user or duplicate result |
| C · request | Unchanged, resize, limit, capability drop, text substitution, upload/fallback, HTTP 400/413, WebSocket suffix, unresolved mapping | Mock wire bytes and order vs attempt records; retained original; explicit partial coverage when needed |
| D · publication | Small, single oversized, folded overflow, repeated file, missing/tampered bytes, unsafe path, interrupted write, relocated ZIP | Both streams readable, expected retention, verified reachable bytes only; missing required bytes block release |

Start with descriptor/ownership and bounded publication (A/D), then capture
attachment changes (B), then converter and wire coverage (C). Gate blob
release on a local paired trial and a round trip of the reviewed evidence ZIP.

### Executable checks

Run from the fast-agent root:

```bash
uv run --no-sync pytest -q tests/unit/fast_agent/trace/ \
  tests/unit/fast_agent/llm/providers/test_chat_prompt_image_limits.py \
  tests/unit/fast_agent/llm/providers/test_image_fit_decisions.py
```

| Group | Regression tests under `tests/unit/fast_agent/trace/` | What they establish today |
| --- | --- | --- |
| A | `test_media_ingress.py` | Mixed PNG/WAV/PDF bytes and repeated occurrences across owners; excluded native and nested error results leave no payload or fingerprint. |
| B | `test_media_attachment.py` | Local PNG re-save and BMP conversion, staged digest vs actual continuation, text-only receipt, generated preview vs saved original. |
| C | `test_provider_image_fit.py` | Duplicate images under count and byte limits, retry decisions vs mock HTTP bodies, and unchanged source history. |
| D | `test_media_publication.py` | Caller-supplied digest-only and relative references survive SDK consolidation; a supplied blob resolves after relocation. |

`test_media_publication.py` and `test_blobs.py` also check automatic storage,
corruption, relocation, and publication for a 12 MiB payload and two folded
6 MiB slices. The provider tests include two normal agent turns with repeated
images. These checks do not prove hidden SDK retries, every converter or
post-upload representation, or remote transport. In particular, a successful
Copilot upload can change the fitted bytes; its report is partial.
