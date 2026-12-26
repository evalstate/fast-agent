# ATIF v2: canonical actions and reliable collection

26 December 2026 · fast-agent 0.11.6 development · Harbor PR [#2365](https://github.com/harbor-framework/harbor/pull/2365) (`d9d96d450` baseline)

Strict ATIF validation and event/trajectory comparisons did not catch this gap:
`canonical` is optional, and `atif.consolidate` is not the adapter normalizer.
Our pre-release writer produced valid files with no canonical actions. Test
*which operations can be understood across harnesses*, not just validity.

## Implementation order and ownership

1. **Recorder** — preserve raw actions and configured agent identity; give the
   harness a stable identity. Add one scoped path for canonical facts at actual
   dispatch, completion and child launch. Keep nested calls correlated without
   fabricating model turns or relabelling the outer script.
2. **Tool owners** — independently instrument filesystem, shell/process, and
   MCP/Code Mode dispatch. Use known routes and structured results, not a
   model-provided name, free-text output, or a second execution. Map agent
   coordination, skills and discovery where the evidence supports it. Preserve
   failure, omission and privacy semantics. No legacy dual write.
3. **Harbor** — independently work from the open PR head. Recover verified,
   trace-relative media when bulk transfer fails. Validate output and media
   before discarding a v1 fallback. Do not follow untrusted paths or replace
   direct evidence with conversion.
4. **Integration** — exercise actual tool dispatch, rejections, nesting, and
   parallel calls; verify raw evidence, canonical semantics, and journal parity.
   Review SDK discovery options separately from native recording. Update the
   public guide and examples at the level users need to interpret a recording.
5. **Review and publish** — use Claude Code for independent review, resolve
   findings, regenerate all synthetic examples together, check strict validation,
   consolidation, media, privacy, links and checksums, then verify bucket readback.
6. **atif-scan** — after recorder work, assess the working tree against the new
   traces. Identify improvements to cross-harness classification, lineage,
   evidence coverage and double counting. Preserve unrelated in-flight work.

References: [adapter guide](https://atif.harborframework.com/guides/writing-an-adapter),
[canonical catalog](https://atif.harborframework.com/spec/v2.0/references/canonical-actions).

## Results and acceptance checks

- The producer is `fast-agent`; `agent.role` identifies the configured worker.
  Use the installed ATIF store with an explicitly chosen directory to discover
  finished pairs by run ID. It does not turn saved conversations into live
  execution evidence, or relocate media. Keep the full directory.
- Dispatch identifies the operation. Updates add results to that operation,
  not to a sibling, parent or second invocation. Raw declarations and errors
  remain intact. Map arbitrary MCP tools to the verified route, not to a file
  operation inferred from their name. A patch describes multiple effects but
  has one receipt. The recorder tests exercise those distinctions through
  the real dispatch paths, not just a schema or label table.
- Harbor `a9fde960a` on `atif-integrity-2365` checks direct v2 before removing
  v1 and recovers digest-addressed media before bulk log download. Testing the
  published corpus as Harbor artifacts accepted 48 nonempty trajectories and
  retained the fallback for the interrupted journal and the events-only,
  zero-step example. All 15 referenced blobs were found. Removing a dependency
  prevented deletion. Remote transport limits remain provider-dependent.
- Reproduced and downloaded the [14 public groups](https://huggingface.co/buckets/evalstate/atif-v2-demo).
  All 129 files matched, all 99 v2 files passed strict validation, and all
  49 completed pairs agreed. Treat the deliberate interruption separately.
  For publication, check the **operations** in group 14 as well as file
  validity: 21 mapped out of 23 reported calls, including the two inner
  operations of one script. The denied and undecodable skill reads are not
  activations. Do not optimize for 100% mapping.
- Claude Code reviewed recorder, Harbor and scanner changes. Regression tests
  cover repeated operations, symlinked workspaces, escaped worker links,
  malformed media records, stalled transfers, cancellation, patch operation
  mismatches and redacted nested calls.

## Extension cleanup

Keep a standalone event only when it carries evidence the action cannot.
Native rejections keep their error, feedback and dispatch metadata; only
unbound requests need `action.rejected`. A nested subagent link belongs
on `canonical.subagent.trajectory_id`; `action.child` covers additional
children and other relationships. A Herdr launch records the terminal as
`task_id` beside the canonical operation and its optional worker URI.
`hc.launch` is the fallback when no action can own the launch. The nested
ledger remains necessary while [ATIF #42](https://github.com/harbor-framework/atif/issues/42)
is open.

The [mapping table](../docs/guides/atif.md#canonical-action-mapping)
describes the shipped operations. In the refreshed corpus, `atif-scan`
reports the same rejection reasons and evidence gaps with and without
error output as before the cleanup.

## Test results

- fast-agent: 321 focused tests passed; strict documentation build passed.
- Harbor: 20,305 passed, 102 skipped, one permission assertion failed during
  the full unit run. Both the PR baseline and the new commit create mode
  `0664` under umask `0002` and `0644` under `0022`; the test requires `0644`.
  The post-review focused run under `0022` passed 835 tests, including that
  assertion, with three skipped. No permission policy was changed.
- atif-scan: 9,029 passed, two skipped, 18 expected failures. The post-review
  focused suite passed 297 tests with one skip.

## Downstream: atif-scan

Read `inputs[].atif_v2.canonical_actions` for counts, not evidence of success.
The reader compares only supported targets and preserves the original evidence
when they differ. It binds cumulative nested snapshots to an exact dispatch
and keeps a compatible redacted static candidate inspectable without counting
it again. Across the downloaded recordings, both formats gave the same counts:
37 mapped operations among 62 recorded calls, including three mapped nested
calls. These are synthetic fixtures, not a coverage estimate for production.

The next useful comparisons are by harness and operation, with explicit
denominators for declarations, receipts and rejections. Child navigation
could also resolve verified in-document trajectory IDs. Do not fetch worker
URIs, expose free-form roles or infer a child execution from a launch alone.
