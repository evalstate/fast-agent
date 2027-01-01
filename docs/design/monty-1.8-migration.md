# Monty 1.8 migration: shrink the sandbox contract

**Decision:** start with `pydantic-monty==1.8.0b4` on an isolated integration branch. The point is to remove special cases, not to expose every new feature or maintain a second runtime. Keep the current release branch on 1.7.0 until the adoption gate. No new agent settings, automatic version detection, additional file helpers, or general-purpose checker bypass.

**Starting point:** fast-agent `0.11.5` at `d0c012cfb` (the later shell-test-only commit does not change PTC). Local trial outputs are in `.artifacts/monty-1.8.0b4/` and `.artifacts/ptc-file-panel-{01,02}/`, not required to build or test the project. Archive the inputs, aggregate results and review findings separately; never check in histories or provider credentials.

**Progress:** M1–M4 complete on the integration branch. M5 skipped: the inventory stays. See the [generator trade-off](#m4c-decision) and [validation record](#m6-validation-record) before deciding on a prerelease. No release approval implied.

## Decision: preserve short scripts by handling diagnostics correctly

**Block demonstrated mistakes, not uncertainty about a runtime value.** The goal is correct results on the first model proposal with the expected effects, not fewer type diagnostics. This checked script from Sol 6.2 must run unchanged:

```python
r = await title()
print(r.strip().upper())
```

With a wrapped text result of `"  April: draft  "`, require `APRIL: DRAFT`, exactly one `title` dispatch and no corrective model turn. A rewrite that silently prints nothing on an unexpected value is not an improvement.

Both Monty versions flag that expression, `x.get("s").upper()` and `re.search(...).group(1)`. In 1.7 `error[unresolved-attribute]` covered both uncertain and impossible accesses. fast-agent's `_only_false_positives()` allowed them through. The beta splits these into `missing-union-attribute` and `missing-attribute`. Our old matcher recognises neither. This is a fast-agent compatibility decision, not a new requirement to write guards. Other upstream changes, such as rejecting the unsupported `gather` keyword, are real and useful.

Keep checking on, retain truthful stubs, and change the decision in `src/fast_agent/ptc/runtime.py`. Do not treat the mere presence of a union as a reason to bypass a diagnostic. No speculative return types, mandatory guards, general prompt expansion or automatic replay after execution. **Compare execution policy against 1.7**, not against the unmodified beta's accidental rejections.

## M0 · Evidence before editing

| Question | Observation | Consequence |
|---|---|---|
| Is a version bump enough? | PTC + contract panel tests: 1,812 passed on stable; 1,801 passed / 11 failed with the beta. Nine failures expect old limitations. Two exercise checker and hint changes. | Keep the beta override for diagnosis. Do not merge a red pin-only change. |
| What is genuinely simpler? | 11 → 45 passes on 72 *gap-focused* probes. Checked `map`, `os.walk` and `os.scandir` actually run without fallback; native Path sorting and `next(generator)` work without wrappers. | Remove these exceptions one by one. This is not a 4× task-success improvement. |
| Can file handling be simplified? | Panel 01 compatibility probes: 27 → 28 of 43. Of 298 historical incompatibilities only one involved bytes regex; 169 exclusive creates, 120 Path options, 7 `subn` and 1 update mode remain unsupported. Returning `str` from either path callback still breaks `.exists()`. | Keep `PurePosixPath`, allowlisted environment / HOME, file policy and the create-only guidance. No exists-then-write substitution. |
| Which behavior must we keep? | Panel 02 first proposals passed 4/48 originally, 28/48 with only editor docs, 47/48 with explicit Files guidance. New recovery hint 42/42 vs 24/42 old. | Preserve the sentence with the best static grade, built-in editor availability check, and recovery behavior. These were static grades, not executed tasks. |
| Is the prompt the right place to save? | Two tokenizer counts below. Removing Python prelude code or exception branches does **not** directly remove model tokens. Warm microchecks were ~1.6–1.8 ms faster; no end-to-end speed claim. | Count model-visible text separately from retries and sandbox wall time. |

### Local history backtest

Matched 32,313 of 32,334 previously indexed work calls in 656 directories. Of 785 flagged errors, the broad diagnostic screen found 47 candidates. Twelve path-ordering and nine iterator errors overlap existing workarounds. The other candidates were 16 relative-path errors, seven `shlex` imports (six mentioned split/quote), two `ast` imports (neither mentioned `literal_eval`) and one HTML escape mention. **Not** 47 recovered calls: 36 flags involved remaining gaps, 20 other modules and 682 were unclassified; the versions vary and no user code was executed.

32,191 scripts parsed for shape counts. 1,124 used generator expressions, 57 used `next(generator)`, 627 called `sorted`, 10 used immediate match-result access (eight without a recorded error), and one used the unsupported gather keyword. No direct `next([…])`, `len(generator expression)` or direct generator indexing detected. Aliases and variables can hide these patterns. Test previously unflagged idioms, not just failures. Only count a synthetic replay as successful after checking output and effects.

### Benchmark backtest

The primary dual-file-tool slice contains 1,320 trials (865 TB21, 455 TB41 subset) across five model labels and fast-agent 0.10.83, 0.10.86 and 0.11.2. All 86,400 outer calls matched their indexed traces. Of 7,189 flagged calls, 110 in 81 trials matched gains (including 34 bytes-regex, 22 difflib and 21 Latin-1); 231 in 175 trials matched gaps still present, notably `struct` (88) and `glob` (73). None matched exclusive/update mode here. Use these as priorities, not estimates of task reward.

130 **unflagged** calls across 16 trials chained `re.search(...).group(...)`. Of those 130, 127 mention common I/O calls and five have an earlier line with `await` (syntactic, not proof of side effects). Separately, 1,263 unflagged calls used generator expressions; sets may overlap. Nemotron contributes 82% of flags; excluding it leaves 26 potential gains among 1,272 flags and 38 exposed regex chains. Versions, checker settings and repeated calls confound comparisons. Do not subtract exposure counts from failure counts. Preserve the regex idiom and measure what happens on both hits and misses.

### Static prompt budget

| Rendered surface | Current | Concise full inventory | Short examples |
|---|---:|---:|---:|
| Minimal | 733 | 718 | 636 |
| Bash + files, media, deferred search | 2,386 | 2,371 | 2,289 |
| PowerShell equivalent | 2,392 | 2,377 | 2,295 |

`o200k_base`, tool description only. Corresponding `cl100k_base` deltas: −14 and −95. These are **drafts**, not measured provider savings. Both change only version and module/syntax prose. 47 candidate imports worked vs 32 on stable with type checking both on and off (including `os.path`). Importable ≠ fully supported: `ast.literal_eval` works but `ast.parse` does not; `pydantic` imports but `BaseModel` does not. Never imply a full package. Keep a truthful compact inventory as control. A false promise or a speculative extra retry is not worth 82 more tokens saved.

## Sequence and stopping rules

Each step below has its own review and stopping point. Use an isolated worktree and `uv run` there. Label experiment-only results by exact commit, distribution versions, host Python, surface and checker setting. M1–M3 can use `uv run --no-sync --with pydantic-monty==1.8.0b4 python -m pytest ...` against the unmodified pin. During staging the only allowable beta failures are the 11 named M0 cases and two M1 cases below until their respective fixes. Run new regression tests red/green locally; ship them with the fix. Do not land temporary expected failures, skip coverage, or ship partial migration commits.

### M1 · Freeze behavior, not error strings

Add small handwritten contract fixtures under `tests/unit/fast_agent/ptc/` using real Monty and a recording dispatcher. Cover successful dynamic data, wrapped FastMCP returns, guarded matches, valid kwargs, concrete wrong calls, mixed diagnostics, and non-execution after a blocking diagnostic. Record **result, dispatch arguments/count, file state and advice**, not just success/failure. Characterize current violations separately from new regressions.

**Gate:** green on 1.7 for the common contract, known differences enumerated on beta. Include read-only/write-only/neither/both, an allowlisted variable plus a denied sentinel, HOME, file limits, path resolution, canceled operations, tool collisions and resumed sessions. Preserve existing access semantics; the working directory is not a filesystem jail. Use only synthetic files, ephemeral state and fake tools. Exercise `open`, Path, walk and scandir with checking on/off, relative parents and symlinks inside the fixture. Check unhandled OS callbacks and no leakage of non-allowlisted environment data. M0 separately confirmed `os.open` is unavailable, independent of `os.close`. Round-trip fast-agent tool bindings and saved data across upgrade and rollback; each sandbox itself is fresh.

### M2a · Make retry decisions robust on both pins

Separate classification from advice. Inspect the diagnostic code and type information, not quoted user data. `"Any"`, `"a | b"` and `"error[not-iterable]"` passed to an integer parameter must not trigger a retry. Preserve the original diagnostic when rejecting. Require zero dispatches even with `await record()` before the invalid call.

Keep valid dynamic kwargs, omitted optional fields, nested typed objects and widened enums working. Reject identifiable direct errors and inline `Literal`/`None` mismatches such as `take(**{"n":"bad"})` and `take(**{"n":None})` for required `n: int`. Do **not** make a false rejection of a valid named mapping a passing test. Monty can report the very same literal mismatch against an omitted parameter and an explicitly wrong one (see evidence below). Where the classifier cannot tell, preserve 1.7 behavior for that ambiguity and document the limitation. Do not reconstruct Python data flow or quietly expand the scope of retries. Freeze existing non-`Literal` unpacking ambiguities (including `float` and container cases below) as comparison controls, not promises of input validation. The tool must validate inputs.

**Gate:** replay the concrete, nullable, enum, nested and mixed controls on both pins. Compare results and exact dispatches. Confirm quoted markers cannot select a diagnostic class. A separate pre-existing issue that cannot be fixed without rejecting known-good code is not a prerequisite for the 1.8 upgrade.

### M2b · Replace the attribute classifier; land with M3

Use the existing `_feed()` path. Monty checks before executing user code. Only a **pre-execution** `MontyTypingError` for which **every** diagnostic qualifies can lead to one internal `feed_run(..., skip_type_check=True)` of the same code. This skips checking for the entire script, not one line. No model retry, source rewriting, second set of stubs or change to file access, resource limits or dispatch. Never retry a runtime exception, cancellation or partial execution.

**Classify the diagnostic, not the example.** Replace the old `unresolved-attribute` exception with eligibility for `missing-union-attribute` where Monty reports a missing attribute on one alternative, not on the type as a whole. Use the actual error code in the diagnostic header, never a token inside a message or literal. Do not maintain a list of methods, exact receiver spellings or tool names. A union in an unrelated error is not sufficient. Keep any exclusions tied to a concrete counterexample. This is a proposal to validate against 1.7, not a claim that every dynamic access succeeds.

| Situation | Decision and permanent real-Monty tests |
|---|---|
| Possible regex miss | Allow direct and assigned `.group()`, `.groups()`, `.start()` and `.span()`; include bytes on beta. Hit returns the capture. Miss reports the runtime error and completed calls without replay. Keep guarded hit/miss and the original unguarded preimport test. |
| Optional lookup | Allow `x.get("s").upper()` for dynamic tool data **and** `dict[str, str]` with a present string. Test a missing key too. Never invent a default or hide the failure. |
| Wrapped return | Require Sol's exact script and the M1 wrapped-label case. Also test the other direction: `r = await label(); print(r.get("structured_content"))` works on a real media envelope and fails visibly on plain text. Keep guarded branches. |
| `missing-attribute`, e.g. `(1).upper()` or `(await label()).bogus()` | Deliberate improvement over 1.7: reject before any call when the attribute is missing altogether. Check for runtime-valid stub gaps before accepting a newly blocked case. |
| Unknown or incomplete diagnostics, invalid awaits, missing imports/names, identifiable bad arguments or any mix containing a blocker | Reject the whole script. Put a fake mutation before the errors and test both diagnostic orders; zero calls and unchanged file state. |
| Checked `gather(..., return_exceptions=True)` | Block and suggest `settle` only for that keyword on `gather`. Preserve unchecked runtime and `Semaphore` batching advice. |

**Gate:**

1. Verify both orders of an eligible M2a + M2b pair execute once. Test quoted diagnostic text, look-alike locals, long types, truncation and a blocker after many eligible errors. An identical diagnostic cannot establish tool provenance. Preserve unrelated indexing, iteration and operator behavior without broadening it. Report the `callable` discrepancy upstream rather than adding a shim.
2. Exercise a fake mutation before both a regex hit and a miss. Require exactly one mutation per invocation and a visible error naming the completed action on miss. Test concurrent siblings settling after failure. No automatic replay; a later model turn is not deduplicated. Track internal attempts separately from model turns.
3. Compare the 44-case matrix plus 96 follow-up controls **in both directions** with 1.7. Require zero unexplained new dispatches or newly blocked working scripts. Replay the same 30 synthetic proposals: recover each of the seven lost successes with correct output and calls, not just 28 executions. Keep the two pre-existing overload failures distinct. Record intentional differences and update `docs/update-exceptions.md`.

### M3 · Pin and correct the advertised boundary

Change only the umbrella pin and regenerate `uv.lock` (trial changed umbrella/client/runtime only). Land the beta-specific M2 adjustment with the pin. Update `ptc/prompt.py`, `ptc/stubs.py`, runtime hints and their tests together. Monty now reports Python 3.15.3. Keep a **single** reviewed source of supported module names for reservations and full guidance; model-facing names can be a subset. No import scan at prompt-render time. Test new name collisions (`io`, `string`, `token`, `types`), deferred and retired tools and restoration of a previous session. Never silently route an old name to a different function.

Replace obsolete rejection tests with positive behavior for generators, `del`, decorators, `super`, codecs, bytes regex, `io` and `difflib`. Remove inaccurate hints; retain real limitations including async syntax, `except*`, `struct`, `Path.home`, exclusive/update open modes and Path options. Test the remaining hints with and without a shell. Keep the preimport regex expression unchanged; use M2b to verify hit, miss and prior effects. Keep the legacy comparison arm and historical panel snapshots identifiable; do not refresh digests or reference answers just to get green tests.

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

Run locked CI-equivalent tests on 3.14/3.15, minimum-host smoke tests, clean wheel install via pip and uv on supported targets, and a small end-to-end sandbox smoke from the installed wheel. Confirm the release lock includes the exact, obtainable three packages. Test cancellation, resource bounds, history restoration, file policy and shell-less recovery. Compare matched synthetic outcomes for dynamic results, guarded and unguarded regex, file creation, remaining gaps, iterators and access denials. Use the historical cohorts to weight priorities, never as observed beta task scores. Record net removed shims, retry paths, rendered tokens and any deliberate compatibility break.

**Gate:** no unexplained failure or side-effect regression. Prefer a stable 1.8.x if available and rerun the same gates. A prerelease rollout requires explicit sign-off and retained wheels. Roll back the whole migration to the known green 1.7 pin, lock, prompt, hints and tests together; retain independently verified pre-existing fixes. Do not silently fall back at runtime.

## Review protocol

At each completed step, hand the diff, before/after observations, tests and open questions to an independent `codexresponses.gpt-6.3-astra?reasoning=high` worker and Claude Code (read-only). Keep raw sessions, benchmark transcripts and secrets out of review packets. Require a concrete counterexample or contract test for each blocker. Resolve findings and rerun before beginning the next step. Record accepted trade-offs, reviewer dissent and a rollback point; stop for a decision on any new capability, broadened execution, or material change in behavior.


### M0 acceptance record

Astra workers `monty-check` and `monty-bench` reviewed the baseline and built the checker and benchmark probes. `monty-plan` and Claude Code independently reviewed the plan; Claude Code also reviewed M0. Their final recommendations agree: proceed to M1, **not** adoption. M2b supersedes the original guard proposal: distinguish missing attributes on one alternative from impossible accesses and unrelated union errors. The privacy boundary for backtests is local aggregate analysis only: never run archived scripts or give raw histories to reviewers.

The 11 beta-only failing cases to retire, all under `tests/unit/fast_agent/ptc/`:

| Stage | Tests and parameter cases |
|---|---|
| M2b + M3 (2) | `test_preimported_stdlib_modules_work_without_import`, `test_gather_return_exceptions_and_semaphore_give_targeted_hints` |
| M3 (6) | `test_documented_sandbox_modules_match_the_installed_monty`, `test_error_hints_do_not_invent_a_shell`, both `test_binary_data_errors_suggest_system_python_only_with_shell` cases, both `test_monty_1_7_error_hints_for_unsupported_imports_and_syntax` cases |
| M3 (3) | `test_sandbox_gaps_point_at_the_system_python` for `str.maketrans`, `int.to_bytes`, `difflib` |

For the next review, compare `uv run --no-sync python -m pytest -q tests/unit/fast_agent/ptc tests/unit/examples/test_ptc_contract_panel.py` with the beta override above. Local evidence: `checker/extended.py`, `boundary.py`, `inventory.py`, `tokens.json`, `history_shapes.json`, `bench/README.md`, `bench/chain.json`, `reviews/`. Keep a portable synthetic core in the test suite rather than depending on these private files in CI.

### M1 acceptance record

At `79010d1c0` with tests only, CPython 3.15.1: 1,837 passed on 1.7; 1,824 passed and 13 failed on 1.8.0b4. The additional failures are `test_checked_dynamic_tool_results[optional_attr]` and `[wrapped_attr]` (M2b). No skips or expected failures added. After Astra and Claude Code review, isolated the `None` rejection, anchored diagnostics, separated parent/symlink parameters and set a synthetic HOME distinct from the sandbox cwd. Reran the two edited files: 250 passed vs 240 passed / the same 10 runtime failures. The other three failures are the tool-text cases above.

Access checks include actual file contents and non-creation. Existing limit, cancellation, binding and session tests remain in the full suite. Eight synthetic three-process save/restore/rollback chains passed across checker modes, upfront/deferred tools and stock/simulated module reservations. Existing names must survive new reservations; verify again with the M3 implementation. Both reviewers found no outstanding blocker for this baseline. M2b now requires unguarded compatibility. Roll back M1 independently; no runtime or dependency change.

### M2 evidence and trade-offs

- **M2a trial, not acceptance:** 1,858 passed on 1.7 vs 1,845 passed / the same 13 failures on beta; 26 focused cases per pin after review. With `v: Literal['c'] = 'c'`, the same error arises for `orders__get_orders(**d)` with `d={'customer_id':v}` and `d={'customer_id':v, 'status':v}`. Claude Code raised the precision issue; Astra favoured rejecting both. The revised plan prioritises the valid call and defers indistinguishable errors. Existing ambiguous arguments such as `**{'n':[1]}` and `**{'n':1.5}` can reach the fake tool. Rollback point: `44c2a91ad`.
- **Rejected alternatives:** 44 controls plus 96 more exposed problems with changing return types instead. `Any` allowed bogus attributes. A synthetic dict subclass or a string-only return hid reachable branches with bad calls because actual values include real dicts and media envelopes. A second check with alternate stubs still cannot predict missing data. Do not solve this by changing the advertised contract.
- **Matched proposals:** DeepSeek V4.1 Flash, Helium and Sol 6.2 each supplied ten proposals on targeted synthetic tasks. 28/30 executed on 1.7, 21/30 on stock beta, 28/30 with experimental diagnostic handling. The seven losses were three regex and four wrapped-string cases. No first proposal exposed the separate optional lookup regression; retain its handwritten test. Execution is not task success. In a separate stress replay with the promised build ID missing, two original scripts failed after one fake creation each on 1.7; preserving compatibility accepts that risk, not duplicate execution.
- **Cost:** All seven recovered on the next turn with or without extra hints. Median length rose from two lines to four without hints, five with hints. For the 18 regex/title tasks, stock beta ran 9/18 original proposals. With a 31-token note it ran 18/18 fresh proposals but scripts grew longer. The 62 generations comprise 30 originals, 14 repairs and 18 with the note. Do not charge every prompt for this. 62 generations cost approximately $0.13 at catalog rates, not an invoice. Keep cumulative inference testing below $50, using only the three approved routes.
- **Historical exposure:** The later aggregate-only scan matched 32,132 work calls rather than 32,313 as local histories changed. It found 13 unflagged calls without a visible regex guard in 32,010 parsed work scripts and 182 in 85,365 parsed benchmark scripts (broader than the direct chains above). Zero and two flagged calls respectively mentioned a missing `group` on `None`. No explicit `Literal` annotations found. These are syntactic signals, not observed beta regressions. Local evidence under `migration/{guards,exposure,shape}/`; no archived code replay or dependency on those files in CI.

### Revised plan review

Astra and Claude Code both identified short scripts that a three-shape allowlist would reject. On the two pins, the same unguarded envelope `.get()`, typed dictionary lookup and regex `.groups()`, `.start()` and `.span()` ran on 1.7 and were blocked on stock beta. In a separate mixed control both versions reported the final invalid argument after 60 attribute diagnostics and dispatched nothing. These observations motivate the category-based M2b tests above. The 28/30 experimental result used narrower matching; the revised classifier still needs implementation and full comparison.

### M2a acceptance record

The revised classifier retains valid named mappings, merges and comprehensions. For an `invalid-argument-type` diagnostic on a `**` argument it uses host AST positions to distinguish explicit keys, including multiline and parenthesized dictionaries. It never evaluates sandbox expressions. An ambiguous named mapping can still pass an incorrect value. No changes to the tool boundary or pin.

Astra and Claude Code reviewed the diff. The 29 focused tests passed on both pins, including the nullable and omitted-parameter controls, plus separate probes for Unicode columns and computed mappings. M2a PTC + contract panel: 1,863 passed on 1.7; 1,850 passed / exactly the same 13 known failures on beta (before the M2b test file). No new inference. Rollback point: `d7fd6038f`.

### M2b + M3 acceptance record

- The checked classifier recognizes `missing-union-attribute`, not `missing-attribute`, and rejects incomplete or mixed blocking reports. All seven lost first proposals recovered with their exact results and dispatches. All 30 proposals and 18 missing-data variants matched 1.7 behavior (28/30 ran, 23/30 met the strict output and call rubric). No new generations. In 140 controls there were no new dispatches or retry anomalies. 28 runtime failures were stopped before execution, and a bound `dict.get` case now works. Four superficially successful cases now block: three sent wrong literals to a nonvalidating fake integer tool; one had an impossible `dict.bogus()` in a branch not taken for that sample. Both reviewers accepted these differences.
- 1,918 PTC + contract-panel tests passed with the locked beta on 3.15.1. Only the Monty umbrella, client and runtime changed version in the lock. Clean pip (3.12), uv (3.15), `uv tool install` and a separate consuming project (3.14) ran the installed wheel smoke with no prerelease override. Only 1.7.0 was stable at the index check.
- Both checker modes imported 47 names, including `os.path`. New canonical bindings reserve all 46 top-level names. Four real synthetic upgrade/rollback chains preserved old names and data. Astra found a separate profile-only collision: `io_tool()` reached `io` because that arm lacks a ledger. Preserving the old reservations for profile allocation only fixed the reproduced misroute. Claude Code prompted a public built-in method probe: the old blanket hint no longer had a demonstrated positive and misdirected typos, so it was removed.
- Reviewed full surface records before replacing digests: zero of 60 direct rows changed. Only Python version and module/syntax lines changed in the 60 profile rows; no signature, routing metadata or file guidance drift. Historical panel snapshots remain frozen. Measured minimal/Bash/PowerShell descriptions: 717/2,370/2,376 `o200k_base` tokens (−16 each; −15 each `cl100k_base`). No extra guard instructions. Roll back M2b and M3 together to `7dbb500ff`.

### M4a and M4b acceptance record

- `95f25b6c9`: removed the `sorted` wrapper. Native sorting matched CPython 3.12–3.15 on mixed relative and absolute paths, including `/` before `.`, which the wrapper got wrong. Explicit keys, reverse, directory results and mixed-type failure passed.
- `66872aa9d`: removed `_STUB_GAP` from retry eligibility and I/O hints. Checked `map`, `os.walk` and `os.scandir` together in a populated directory without reaching the retry classifier. The 16-case permission matrix passed across both checker modes.
- Both diffs independently passed 1,918 PTC and contract-panel tests and both reviews. These removals depend on the beta; neither belongs on 1.7 alone.

### M4c decision

The initial M4c attempt was reverted to isolate a regression that persists even with the `next` wrapper. A bare Monty probe on CPython 3.15.1 needs neither fast-agent nor a real tool:

```python
import asyncio
from pydantic_monty import AsyncMonty


async def main():
    calls = []

    async def ping(x):
        calls.append(x)
        return x

    async with AsyncMonty(min_processes=1, max_processes=1) as pool:
        async with pool.checkout(type_check=False) as session:
            code = "import asyncio\nawait asyncio.gather(*(ping(i) for i in range(2)))"
            try:
                print(await session.feed_run(code, external_lookup={"ping": ping}))
            finally:
                print("calls:", calls)


asyncio.run(main())
```

1.7.0 returns `[0, 1]` with calls `[0, 1]`. The beta raises `NotImplementedError: external function 'ping' cannot suspend in this synchronous context` with no calls. Prefixing the gather with `await ping(9)` changes calls from `[9, 0, 1]` to `[9]`. A list comprehension inside `gather(*[...])` works on both. The failure is not universal to lazy iterators: `await next(ping(i) for i in range(2))` calls only `ping(0)` on the beta.

With fast-agent, both checker modes, with and without the `next` wrapper, showed the same beta failure. A generator of three `settle(...)` calls also went from three dispatches to zero. Native `next` on pure generators passed lazy consumption, default and exhaustion checks; `next(list)` correctly fails without the shim.

Both reviewers initially recommended waiting. Upstream [explicitly marked the same example as an expected failure](https://github.com/pydantic/monty/commit/92b3277b5755f9643e0212f6b988978b1657ab32). The user accepted this limitation. We removed the `next` wrapper and added a list-comprehension hint on the generator suspension error. No rewriting or replay. Both checker modes have tests for completed-call reporting and a separate corrected submission. Revisit when upstream's `test_llm_gather_fan_out` passes.

#### Static gather backtest

Two independent local AST scans used the M0 indexes. To compare `gather(*(` with `gather(*[`, count actual `asyncio.gather` call sites by their first argument, not textual matches. The AST ignores whitespace, strings and comments. `*[` includes list comprehensions and explicit list literals. No archived script was executed.

| Cohort | `*(… for …)` | `*[…]` | Of which list comprehensions | Generator share of these forms |
|---|---:|---:|---:|---:|
| Work | 55 | 11,780 | 11,780 | 0.46% |
| Benchmark | 1 | 1,792 | 1,750 | 0.056% |

Restricting to a function name in the element, filter or explicit list matching a recorded dispatch in the same script, the corresponding counts are 55 vs 11,679 in work and 0 vs 1,690 in benchmarks (including 41 explicit lists).

For comparison, the following counts **scripts**, once per shape, allowing a starred argument in any position:

| Cohort | Matched / parsed | `*(… for …)` | `*[… for …]` | Literal `*[…]` |
|---|---:|---:|---:|---:|
| Work | 32,054 / 31,932 | 55 | 11,790 | 0 |
| Benchmark | 86,400 / 85,365 | 1 | 1,748 | 42 |

All 55 work cases had no recorded outer error, spanned four session directories, and matched a tool name in that script’s dispatch metadata (52 directly, three via `settle`). 26 had an earlier-line `await`, not proof of a prior side effect. The single benchmark generator case called a local async helper and was already error-flagged; it is not a confirmed tool-call regression. Matching a name is not proof of which expression dispatched. Aliases, indirect construction and unparsable scripts limit coverage. The work history changed since M0: 280 of the original 32,334 indexed calls were unavailable for this scan.

A separate file-operation name screen found 33 work scripts and six benchmark scripts with potential OS calls inside generators. This includes consumers that may work and name collisions; these are not counted as failures. Real `join` / `any` probes with `Path.read_text` / `Path.exists` worked on 1.7 but hit the same suspension limit on the beta. Recommend a loop on that specific OS error, preserving early exit rather than encouraging eager reads.

M4c passed both reviews and 1,923 PTC and contract-panel tests. The list example already appears in the instructions. No new prompt guidance or inference run: the M3 and M4 minimal, Bash and PowerShell descriptions were byte-identical. The 1.7 integration rollback point is `7dbb500ff`.

### M6 validation record

- The integration branch at `e889ad52c` removes both prelude wrappers and `_STUB_GAP` including its hint exception. The one pre-execution checker fallback remains; no runtime retries. Compared with `7dbb500ff`, the three PTC production files are 26 lines shorter in total.
- Matched outcomes, dispatches and retry counts on the 140 controls, 30 first proposals and 18 missing-data cases were identical to M3. All four synthetic session chains (upfront/deferred × checked/unchecked) passed the 1.7 → beta → 1.7 round trip. Both checker modes enforced the 200 ms and 32 MiB test limits and ran a fresh script afterwards.
- On Linux x86-64 the installed fast-agent wheel passed clean pip and uv installs, dependency checks and execution smokes on 3.12–3.15. A separate project and `uv tool` install passed on 3.14, as did the plugin CLI and package install tests. All 85 locked Monty wheel hashes matched non-yanked PyPI entries with no platform tags lost from 1.7. Retained six local wheels (umbrella, runtime and four clients). Other platforms were not executed.
- Ruff format, lint, ty, dead code, CPD and internal resource checks passed. The only formatting fix was two blank lines in the Markdown reproducer.
- Full locked unit suites, Linux: 18,458 passed / 14 skipped on 3.14.9 and 18,457 passed / 15 skipped on 3.15.1 **including focused reruns**. Both initial runs failed a GitHub README fetch (no network) and a read-only rename test (user namespace retained capabilities). Both complete test files passed in the same environments with normal permissions/network (67 each). The rename test also passed offline after dropping capabilities.
- Python 3.12.15 integration: 623 passed, 21 skipped including reruns. The offline run had 612 passes and eight patch CLI stderr failures because the runner exported `UV_NO_SYNC=1` to nested commands outside a project. All 16 patch CLI tests passed unchanged without that variable. The three separately run URL/config checks also passed.
- Astra and Claude Code found no migration-specific blocker, conditional on explaining the CI failures above. Hold the release for explicit beta sign-off, including the OS-generator trade-off. Document both generator limitations and the intentional `next(list)` change in release notes. The latest stable at validation was 1.7.0; rerun these gates on a newer release before changing the pin.

### M7 — natural Python and sandbox guidance

Second pass against `1683e626d`, still on `pydantic-monty==1.8.0b4`:

- Keep documentation in the visible and searchable stubs, not in the generated checker stubs. Describe explicitly typed `**kwargs` in canonical signatures. Check unambiguous scalar extras before execution, but leave computed records, arrays, enums and aliased keys broad in the checker. The stricter version rejected valid scripts, including a `list[int]` passed to an array of numbers. Reject duplicate spellings of one keyword before dispatching that call.
- Refresh the cached description when capabilities such as file access, shell availability, source format or output limits change. Ordinary late functions still use definition deltas. Give recovery advice for named generators as well as generator expressions, without replaying completed calls. The beta limitations and release hold above still apply.
- Measured with `o200k_base`: minimal 717 → 681 tokens, Bash 2,370 → 2,271, PowerShell 2,376 → 2,277. All 60 direct fixtures were unchanged; the 60 profile fixtures changed only in instruction text. No new live model evaluation: these counts measure prompt size, not task success.
- Matched the M6 outcomes, dispatches and retry counts on 140 controls, 30 first proposals and 18 missing-data cases. The PTC and contract-panel suites passed on Linux on both CPython 3.14.9 and 3.15.1 (1,955 each). The guide example ran with checking on and off. Format, lint, ty, dead code, CPD and internal resource checks passed. Astra and Claude Code accepted the revisions after the alias, computed-value and file-access probes.

### M8 — shorter instructions

Compared with `da0f34054` (rollback point), call syntax, concurrency and results now precede the module list. Removed repeated shell return details and shortened quoting guidance. Keep the list-comprehension example, explicit nonzero-exit behavior, status recheck, file limits, media shape and side-effect warning. The process example now retains the new result for inspection.

On `o200k_base`, the compact Bash and PowerShell instruction sections went from 1,204 tokens each to 996 and 999 respectively. Full descriptions: 2,271 → 2,063 and 2,277 → 2,072. The minimal description went from 681 to 627. An offline Sol 6.2 shell render without forced search went from 2,064 to 1,862 (970 for instructions). Function blocks were byte-identical. All 60 direct fixtures were unchanged; the 60 profile changes were confined to instructions. Astra and Claude Code found no blocking regression. These are description sizes, not provider usage or task success rates.
