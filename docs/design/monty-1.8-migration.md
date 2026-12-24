# Monty 1.8 migration: shrink the sandbox contract

**Decision:** start with `pydantic-monty==1.8.0b4` on an isolated integration branch. The point is to remove special cases, not to expose every new feature or maintain a second runtime. Keep the current release branch on 1.7.0 until the adoption gate. No new agent settings, automatic version detection, additional file helpers, or general-purpose checker bypass.

**Starting point:** fast-agent `0.11.5` at `d0c012cfb` (the later shell-test-only commit does not change PTC). Local trial outputs are in `.artifacts/monty-1.8.0b4/` and `.artifacts/ptc-file-panel-{01,02}/`, not required to build or test the project. Archive the inputs, aggregate results and review findings separately; never check in histories or provider credentials.

**Progress:** M1 baseline reviewed; M2a is next. No dependency or production changes yet. Proceed M1 → M2a → M2b + M3 together → M4a/b/c → M6. M5 is an optional wording experiment, not a release requirement.

## M0 · Evidence before editing

| Question | Observation | Consequence |
|---|---|---|
| Is a version bump enough? | PTC + contract panel tests: 1,812 passed on stable; 1,801 passed / 11 failed with the beta. Nine failures expect old limitations. Two exercise checker and hint changes. | Keep the beta override for diagnosis. Do not merge a red pin-only change. |
| What is genuinely simpler? | 11 → 45 passes on 72 *gap-focused* probes. Checked `map`, `os.walk` and `os.scandir` actually run without fallback; native Path sorting and `next(generator)` work without wrappers. | Remove these exceptions one by one. This is not a 4× task-success improvement. |
| Can file handling be simplified? | Panel 01 compatibility probes: 27 → 28 of 43. Of 298 historical incompatibilities only one involved bytes regex; 169 exclusive creates, 120 Path options, 7 `subn` and 1 update mode remain unsupported. Returning `str` from either path callback still breaks `.exists()`. | Keep `PurePosixPath`, allowlisted environment / HOME, file policy and the create-only guidance. No exists-then-write substitution. |
| Which behavior must we keep? | Panel 02 first proposals passed 4/48 originally, 28/48 with only editor docs, 47/48 with explicit Files guidance. New recovery hint 42/42 vs 24/42 old. | Preserve the exact winning sentence, built-in editor availability check, and recovery behavior. These were static grades, not executed tasks. |
| Is the prompt the right place to save? | Two tokenizer counts below. Removing Python prelude code or exception branches does **not** directly remove model tokens. Warm microchecks were ~1.6–1.8 ms faster; no end-to-end speed claim. | Count model-visible text separately from retries and sandbox wall time. |

### Local history backtest

Matched 32,313 of 32,334 previously indexed work calls in 656 directories. Of 785 flagged errors, the broad diagnostic screen found 47 candidates. Twelve path-ordering and nine iterator errors overlap existing workarounds. Two `ast` imports did not mention `literal_eval`. The strongest incremental signals are 16 relative-path errors, six `shlex` split/quote mentions and one HTML escape mention. **Not** 47 recovered calls: 682 failures were unclassified, the versions vary and no user code was executed.

32,191 scripts parsed for shape counts. 1,124 used generator expressions, 57 used `next(generator)`, 627 called `sorted`, 10 used immediate match-result access (eight without a recorded error), and one used the unsupported gather keyword. No direct `next([…])`, `len(generator expression)` or direct generator indexing detected. Aliases and variables can hide these patterns. Test successful historical idioms, not just failures.

### Benchmark backtest

The primary dual-file-tool slice contains 1,320 trials (865 TB21, 455 TB41 subset) across five model labels and fast-agent 0.10.83, 0.10.86 and 0.11.2. All 86,400 outer calls matched their indexed traces. Of 7,189 flagged calls, 110 in 81 trials matched gains (including 34 bytes-regex, 22 difflib and 21 Latin-1); 231 in 175 trials matched gaps still present, notably `struct` (88) and `glob` (73). None matched exclusive/update mode here. Use these as priorities, not estimates of task reward.

130 **unflagged** calls across 16 trials chained `re.search(...).group(...)`. Of those 130, 127 mention common I/O calls and five have an earlier line with `await` (syntactic, not proof of side effects). Separately, 1,263 unflagged calls used generator expressions; sets may overlap. Nemotron contributes 82% of flags; excluding it leaves 26 potential gains among 1,272 flags and 38 exposed regex chains. Versions, checker settings and repeated calls confound comparisons. Do not subtract exposure counts from failure counts. The most important adoption decision is what to do with the regex idiom, not how many modules to advertise.

### Static prompt budget

| Rendered surface | Current | Concise full inventory | Short examples |
|---|---:|---:|---:|
| Minimal | 733 | 718 | 636 |
| Bash + files, media, deferred search | 2,386 | 2,371 | 2,289 |
| PowerShell equivalent | 2,392 | 2,377 | 2,295 |

`o200k_base`, tool description only. Corresponding `cl100k_base` deltas: −14 and −95. These are **drafts**, not measured provider savings. Both change only version and module/syntax prose. 47 candidate imports worked vs 32 on stable with type checking both on and off (including `os.path`). Importable ≠ fully supported: `ast.literal_eval` works but `ast.parse` does not; `pydantic` imports but `BaseModel` does not. Never imply a full package. Keep a truthful compact inventory as control. A false promise or a speculative extra retry is not worth 82 more tokens saved.

## Sequence and stopping rules

Each step below has its own review and stopping point. Use an isolated worktree and `uv run` there. Label experiment-only results by exact commit, distribution versions, host Python, surface and checker setting. M1–M3 can use `uv run --no-sync --with pydantic-monty==1.8.0b4 python -m pytest ...` against the unmodified pin. During staging the only allowable failures are the individually named M0 beta failures not yet addressed. Do not land temporary expected failures, skip coverage, or ship partial migration commits.

### M1 · Freeze behavior, not error strings

Add small handwritten contract fixtures under `tests/unit/fast_agent/ptc/` using real Monty and a recording dispatcher. Cover successful dynamic data, wrapped FastMCP returns, guarded matches, valid kwargs, concrete wrong calls, mixed diagnostics, and non-execution after a blocking diagnostic. Record **result, dispatch arguments/count, file state and advice**, not just success/failure. Characterize current violations separately from new regressions.

**Gate:** green on 1.7 for the common contract, known differences enumerated on beta. Include read-only/write-only/neither/both, an allowlisted variable plus a denied sentinel, HOME, file limits, path resolution, canceled operations, tool collisions and resumed sessions. Preserve existing access semantics; the working directory is not a filesystem jail. Use only synthetic files, ephemeral state and fake tools. Exercise `open`, Path, walk and scandir with checking on/off, relative parents and symlinks inside the fixture. Check unhandled OS callbacks and no leakage of non-allowlisted environment data. M0 separately confirmed `os.open` is unavailable, independent of `os.close`. Round-trip fast-agent tool bindings and saved data across upgrade and rollback; each sandbox itself is fresh.

### M2a · Tighten concrete argument handling on both pins

In `ptc/runtime.py`, separate “can safely retry after checking” from “how to explain a rejection.” The recording dispatcher received `"Any"`, `"a | b"` and `**{"n":"bad"}` for an integer on **both** pins. These are concrete bad arguments, not evidence of a dynamic type. Address independently of the beta. The checker does not replace validation at the tool boundary.

**Gate:** zero calls on statically invalid tool arguments, invalid awaits, bad imports and mixed diagnostics. Correct dynamic kwargs and widened valid enum values still work. Do not apply the literal rule to all indexing operations.

### M2b · Characterize checker decisions; land with M3

The 38-case recording-dispatcher probe found two working idioms blocked by the beta beyond the stock tests: `x = await record(); x.get("s").upper()` and `(await label()).upper()` for a wrapped string. Conversely, a bad concrete attribute and unsupported gather keyword now block before any dispatch. Preserve those improvements.

- Replace, don't accumulate, 1.7-specific `unresolved-attribute` handling. No blanket softening of `missing-attribute` or `missing-union-attribute`. A retry for dynamic data may still fail **after** a tool call: it is compatibility, not a safety guarantee.
- Six follow-up controls confirmed diagnostic text alone cannot distinguish `x.get("rows")[0]` from `None[0]`, or valid wrapped indexing from a bad integer index on `dict[str, Any]`. Measure concrete indexing, iteration and operator errors separately. Try improving the generated return types before adding heuristics. If valid and invalid cases cannot be separated cleanly, stop for a decision on narrowing; don't write a second type checker.
- **Decision required before landing:** a successful unguarded regex match and a real miss both produce `Match | None`. Recommend requiring a guard rather than blindly rerunning and risking an earlier write. Test unguarded hit **and** miss blocked before a fake write, a short guard hint, and guarded hit/miss recovery with one call. Get explicit acceptance for the compatibility break. Changing only the preimport test would hide it.
- Checked `gather(..., return_exceptions=True)` now stops before dispatch. Restore `settle` guidance on that specific diagnostic without retrying. Preserve the unchecked runtime hint and batching advice for `Semaphore`. `callable` works unchecked but not checked: report upstream rather than add a shim.

**Gate:** run the 38 cases plus six controls. Valid dynamic cases return the right value with the expected calls exactly once. Zero calls for identifiable static errors, and no widening of existing exceptions for ambiguous shapes. Record all intentional differences. No disabling the checker.

### M3 · Pin and correct the advertised boundary

Change only the umbrella pin and regenerate `uv.lock` (trial changed umbrella/client/runtime only). Land the beta-specific M2 adjustment with the pin. Update `ptc/prompt.py`, `ptc/stubs.py`, runtime hints and their tests together. Monty now reports Python 3.15.3. Keep a **single** reviewed source of supported module names for reservations and full guidance; model-facing names can be a subset. No import scan at prompt-render time. Test new name collisions (`io`, `string`, `token`, `types`), deferred and retired tools and restoration of a previous session. Never silently route an old name to a different function.

Replace obsolete rejection tests with positive behavior for generators, `del`, decorators, `super`, codecs, bytes regex, `io` and `difflib`. Remove inaccurate hints; retain real limitations including async syntax, `except*`, `struct`, `Path.home`, exclusive/update open modes and Path options. Test the remaining hints with and without a shell. Guard the preimport regex test and separately assert the changed no-match behavior. Keep the legacy comparison arm and historical panel snapshots identifiable; do not refresh digests or reference answers just to get green tests.

**Gate:** build the wheel, verify clean pip/uv installs and smoke the actual resolved runtime before accepting the prerelease pin. Rerun M1 access checks. All PTC + panel tests green, changed expectations reviewed individually, no extra dependencies. Check rendered instructions and name binding, not just module imports. If a legacy surface intentionally changes, explain the delta and verify replay before updating its fixtures.

### M4 · Retire compatibility code in three separate diffs

1. Remove only the `sorted` wrapper. Compare mixed paths, part ordering, reverse, explicit keys, glob/iterdir and mixed-type failure with CPython.
2. Remove `_STUB_GAP` and both consumers’ special handling for `map`, `walk`, `scandir`. Use a temporary populated directory and verify iteration under real permissions, not just attribute lookup. Keep `settle`, preimports, and both path callbacks.
3. Remove only the `next` wrapper. Test lazy consumption, defaults, exhaustion, starred `gather` over fake calls, errors and side-effect counts. Normal Python rejects `next(list)`; do not add a shim to preserve accidental behavior.

**Gate per diff:** focused behavior tests and broader PTC suite pass without the removed code. Update `docs/update-exceptions.md` in each affected change. Revert just the failing removal if needed. No dual implementation.

### M5 · Optional, separately reviewed wording experiment

Compare M3’s concise inventory with an examples-only paragraph on the **same beta**. Keep input format, file rules, function signatures, result handling, cancellation and search identical. Render minimal, Bash, PowerShell, no-editor, no-shell and large catalog surfaces. Check existing contract-panel questions against changed descriptions without moving the frozen control. Measure token deltas and missing or misleading references separately. Use historical operations to construct fresh, safe probes for supported and unsupported imports, shell detours, file guards and ambiguous tasks.

**Gate:** choose the inventory unless short guidance is at least as reliable on matched cases, including less common imports. Require zero new unsafe dispatches, overwrites or false capability claims. Without new sampling report only static costs and compatibility; old answers cannot establish how a model responds to new wording. If needed, propose a bounded paired run separately, measuring per-model first-attempt correctness, retries, total billed tokens, and unnecessary shell calls.

### M6 · Adoption decision

Run locked CI-equivalent tests on 3.14/3.15, minimum-host smoke tests, clean wheel install via pip and uv on supported targets, and a small end-to-end sandbox smoke from the installed wheel. Confirm the release lock includes the exact, obtainable three packages. Test cancellation, resource bounds, history restoration, file policy and shell-less recovery. Compare matched synthetic outcomes for dynamic results, regex guards, file creation, remaining gaps, iterators and access denials. Use the historical cohorts to weight priorities, never as observed beta task scores. Record net removed shims, retry paths, rendered tokens and any deliberate compatibility break.

**Gate:** no unexplained failure or side-effect regression. Prefer a stable 1.8.x if available and rerun the same gates. A prerelease rollout requires explicit sign-off and retained wheels. Roll back the whole migration to the known green 1.7 pin, lock, prompt, hints and tests together; retain independently verified pre-existing fixes. Do not silently fall back at runtime.

## Review protocol

At each completed step, hand the diff, before/after observations, tests and open questions to an independent `codexresponses.gpt-6.3-astra?reasoning=high` worker and Claude Code (read-only). Keep raw sessions, benchmark transcripts and secrets out of review packets. Require a concrete counterexample or contract test for each blocker. Resolve findings and rerun before beginning the next step. Record accepted trade-offs, reviewer dissent and a rollback point; stop for a decision on any new capability, broadened execution, or material change in behavior.


### M0 acceptance record

Astra workers `monty-check` and `monty-bench` reviewed the baseline and built the checker and benchmark probes. `monty-plan` and Claude Code independently reviewed the plan; Claude Code also reviewed M0. Their final recommendations agree: proceed to M1, **not** adoption. The subsequent controls supersede the initial suggestion to accept every union diagnostic. The privacy boundary for backtests is local aggregate analysis only: never run archived scripts or give raw histories to reviewers.

The 11 beta-only failing cases to retire, all under `tests/unit/fast_agent/ptc/`:

| Stage | Tests and parameter cases |
|---|---|
| M2b + M3 (2) | `test_preimported_stdlib_modules_work_without_import`, `test_gather_return_exceptions_and_semaphore_give_targeted_hints` |
| M3 (6) | `test_documented_sandbox_modules_match_the_installed_monty`, `test_error_hints_do_not_invent_a_shell`, both `test_binary_data_errors_suggest_system_python_only_with_shell` cases, both `test_monty_1_7_error_hints_for_unsupported_imports_and_syntax` cases |
| M3 (3) | `test_sandbox_gaps_point_at_the_system_python` for `str.maketrans`, `int.to_bytes`, `difflib` |

For the next review, compare `uv run --no-sync python -m pytest -q tests/unit/fast_agent/ptc tests/unit/examples/test_ptc_contract_panel.py` with the beta override above. Local evidence: `checker/extended.py`, `boundary.py`, `inventory.py`, `tokens.json`, `history_shapes.json`, `bench/README.md`, `bench/chain.json`, `reviews/`. Keep a portable synthetic core in the test suite rather than depending on these private files in CI.

### M1 acceptance record

At `79010d1c0` with tests only, CPython 3.15.1: 1,837 passed on 1.7; 1,824 passed and 13 failed on 1.8.0b4. The additional failures are `test_checked_dynamic_tool_results[optional_attr]` and `[wrapped_attr]` (M2b). No skips or expected failures added. After Astra and Claude Code review, isolated the `None` rejection, anchored diagnostics, separated parent/symlink parameters and set a synthetic HOME distinct from the sandbox cwd. Reran the two edited files: 250 passed vs 240 passed / the same 10 runtime failures. The other three failures are the tool-text cases above.

Access checks include actual file contents and non-creation. Existing limit, cancellation, binding and session tests remain in the full suite. Eight synthetic three-process save/restore/rollback chains passed across checker modes, upfront/deferred tools and stock/simulated module reservations. Existing names must survive new reservations; verify again with the M3 implementation. Both reviewers found no outstanding blocker for this baseline. The unguarded match decision remains open for M2b. Roll back M1 independently; no runtime or dependency change.
