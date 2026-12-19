# Adopting pyteastrainer on an existing suite

An established suite usually comes back RED with most of its tests listed. Gate
it in this order: make the measurement trustworthy, triage what it finds, then
gate new findings against a baseline.

## 1. Record once, with nothing failing

```
pytest -n auto --cov=SRC --cov-branch --cov-context=test \
  --strain --strain-parametrize=warn --strain-show 0 --strain-report strain.json
```

Run it in the environment CI uses. `strain.json` holds every action, the kept
suite and the slowest essential tests; read it rather than the terminal.

## 2. Make what a test reaches a property of the test

The gate compares per-test coverage, so that coverage has to be the same
whatever ran first and on every run. Check this before acting on findings:
record twice with different `-n` and compare the two databases:

```
python -m pyteastrainer.cover first.coverage --diff second.coverage
```

It lists every test whose arcs differ and exits 1 if any do. Each needs one of
these fixes. Fixtures wider than function scope need none: each instance
records into its own context, credited to every test that uses it.

| Symptom | Cause | Fix |
|---|---|---|
| A module's top-level lines credited to whichever test imported it first | lazy imports | `strain_isolate = PACKAGE` imports every module of the package at collection, under `--strain` and `--strain-record` only, and fails the run if one cannot be imported |
| A cached function's body credited to its first caller | `functools.lru_cache` and `functools.cache` | `strain_isolate` calls `cache_clear()` on every such object the package's modules and classes hold before each test |
| The same for hand-rolled memo dicts and once-only flags (`if not _LOADED:`) | module state | an autouse fixture of your own that resets them |
| Branches that vary run to run inside one test | seeds from the OS | `strain_seed = N` seeds `random` and `numpy.random` from `N` and the test id before each test, under `--strain` and `--strain-record` only. Generators it does not reach (`numpy.random.default_rng()`, torch) need a helper of your own that does the same; keep one job that runs with OS seeds |
| Arcs that vary with timing | polling loops, signals, deadlines | leave them; with a baseline they matter only if a kept test's only unique arcs are timing arcs |

A test that covers nothing usually tests code coverage is not measuring. Fix
the measurement before treating the test as redundant or exempting it:

- scripts and other packages: add them to `--cov`;
- code run in worker processes or subprocesses: set `concurrency =
  multiprocessing` and `patch = subprocess` in `[tool.coverage.run]`;
- JIT-compiled kernels: run the gated job with the JIT off (for numba,
  `NUMBA_DISABLE_JIT=1`), and keep a job that runs compiled.

## 3. Triage

Do these in order, because forced tests change which others are redundant.

1. **Set the row.** `strain_cases = function` judges a parametrized test as
   one row, the union of its cases, when the cases are rows of a table.
   `strain_axes = NAME` folds only the cases that differ in a parameter or
   fixture coverage cannot tell apart, such as a backend or a device. Record
   again.
2. **Same-branch pairs** (`same`, `duplicate`): if the flagged test checks a
   different input or property, move that input or assertion into the named
   test as another row of its table; otherwise delete it.
3. **Parametrize cases** (`case`): cut interchangeable samples (seeds, SNRs,
   offsets, lengths) to the cases in `kept`, plus any boundary the test names,
   and reword an "every" the test no longer checks.
4. **Slow essential tests** (`slow` in the report): shrink their inputs to the
   smallest scenario that still reaches the lines only they reach. Check those
   lines with a single-test coverage run before and after.
5. **Subset and union** findings take the most judgement. A test whose branches
   others reach can still be the only one asserting a behaviour; fold that
   assertion in before deleting it. A finding that ends "asserts nothing of its
   own" names a test that only runs the code: the assertion has to move.
6. **Exempt** what is left, with a kind.

## Rows first, exemptions last

Coverage is blind to values: two tests that take the same branches with
different data look identical to it, and the gate keeps one. That is a
statement about structure, not a verdict that the other input is worthless.
The cover keeps tests that assert in preference to tests that only run code,
but it cannot tell which assertion matters. There are three answers, in this
order.

**A row of a table.** An input or expected value that matters keeps its place
as a row that one test checks:

```python
VECTORS = np.array([[0.0, 1.0], [0.5, 0.8776], [1.0, 0.5403]])


def test_cos_matches_reference():
    np.testing.assert_allclose(cos(VECTORS[:, 0]), VECTORS[:, 1], atol=1e-4)
```

A vectorized assertion reports every failing row at once. Where each row
should fail by name, keep `@pytest.mark.parametrize` and set `strain_cases =
function`: the function is one row and stays as long as it reaches something
no other test does.

**An axis.** A fixture that runs every test under two engines, or a `device`
parameter, multiplies the cases without changing the Python branches. Name it
in `strain_axes` and those cases are one row, named by the ids they share
(`test_decode[native]` and `test_decode[python]` become `test_decode`).

**An exemption**, for a test that is redundant by coverage and still has to
stay. `@pytest.mark.strain_exempt(kind=..., reason=...)`:

| `kind` | For | The gate checks |
|---|---|---|
| `outside` | the subject is code coverage does not measure and cannot be made to | `path=` names it; the path exists and is not measured |
| `source` | the test reads source text, documentation or data tables | |
| `differential` | the test holds two implementations to the same result | the test asserts |
| `value` | a boundary each side of a comparison, an absence, a rate: an assertion that cannot be a row | the test asserts |

For every kind the gate also fails a mark without a reason
(`exempt_reason`), a mark with no kind or an unknown one (`exempt_kind`), and a
mark on a test that reaches something no other test does, which would be kept
without it (`exempt_unneeded`). `strain_max_exempt = N` fails the run when more
than `N` tests are exempt; set it to the current count so the number only
falls. The summary line and the report's `metrics` give the count, its share
and the count by kind. With a baseline, the exempt tests are recorded in it,
and a test that is exempt but not recorded fails the run until
`--strain-update-baseline` adds it, so a new exemption is a line in a reviewed
diff.

"Asserts a value coverage cannot see" is true of every assertion, so it is not
a reason on its own. Use `value` when the row and axis answers do not fit, and
say in the reason what the assertion would catch. An exempt test is kept
unconditionally, and every test whose branches it reaches is then reported as
redundant to it; those findings say "is kept by strain_exempt" and list the
test in `because_of_exempt`. The report's `exempt_pushes` maps each exempt
test to the tests it makes redundant, and the run prints the marks that push
out the most, so the cost of each mark is visible.

A `value` or `differential` claim can be checked rather than trusted:

```
python -m pyteastrainer.mutate strain-report.json -- --no-cov
```

For each such exempt test that other tests cover (`exempt_covered_by` in the
report), it changes the source lines the test reaches one operator or
constant at a time, in the importing process only, and runs the test and the
tests that cover it. The test earns its place when it fails on a change those
tests pass. It exits 1 when a test kills no mutant its rivals pass: fold what
it asserts into them or remove the mark. `--test NAME` checks any test or row
the report names, such as a finding you doubt; arguments after `--` go to
every pytest run.

`python -m pyteastrainer.survey . --baseline FILE` lists every mark with its
kind and reason, and the share of test functions that are exempt, accepted in
the baseline, or neither, without running the suite.

## 4. Gate new findings

```
pytest ... --cov-context=test --strain --strain-update-baseline   # once, in CI's configuration
```

Commit `.strain-baseline.json` and point `strain_baseline` at it. CI then fails
only on findings outside it. Generate the baseline with CI's exact command:
worker count, seed variable and `COVERAGE_CORE=ctrace`. Pick the seed by running
the whole suite under it first; a statistical test can fail under one fixed seed
and pass under the next.

- A test that fails during the recording has no coverage context, so it is
  missing from the baseline, and the next green run reports a finding or a
  "fixed" entry for it. Record only from a run with nothing failing.
- The image CI runs must contain the baseline file (add it to the Dockerfile's
  `COPY`) and every file the tests read, or CI collects a different suite.
- Equal-coverage tests are told apart by runtime, so two recordings can accept
  different members of a pair. The solver minimises baseline tests kept before
  anything else, so it usually keeps the unaccepted member and the gate stays
  green. A slower CI runner can still surface a new finding from a flip;
  regenerate the baseline.
- Parametrize merge suggestions are not baselined; set `strain_parametrize = warn`
  until they are dealt with.
- `strain_strict_baseline = true` fails the run on entries that are fixed or
  name a test that no longer exists, so the ratchet only tightens. Without it
  the run notes them; either way rerun with `--strain-update-baseline` and
  commit.
- The run notes a baseline written by another minor version. Regenerate it:
  the rows and the solver's order of preference can differ between versions.

## Upgrading to 0.4

1. Pin `pyteastrainer>=0.4,<0.5` and run the gate once with
   `--strain-warn-only --strain-report strain.json`.
2. Decide the row. Set `strain_cases = function` if parametrized tests are
   tables, and `strain_axes` for backend or device fixtures. Records of a
   sharded run must all use the same setting.
3. Give every `strain_exempt` a `kind`. `python -m pyteastrainer.survey .`
   lists them. For each mark, in order: remove it if the row setting made it
   unnecessary or the run reports `exempt_unneeded`; fix the measurement and
   remove it if the reason is a subprocess, a script or a JIT kernel; fold the
   test into its neighbour if it is another input; otherwise type it.
4. Replace conftest code that imports every module and clears `functools`
   caches with `strain_isolate = PACKAGE`, and code that seeds `random` and
   `numpy.random` per test with `strain_seed = N`. Keep your own resets of
   memo dicts, flags and other generators.
5. Regenerate the baseline with CI's exact command and
   `--strain-update-baseline`. Row names and the cover's preference for tests
   that assert both changed, so entries move.
6. Set `strain_max_exempt` to the exempt count the run prints and
   `strain_strict_baseline = true`. The baseline now lists the exempt tests;
   a later mark that is not in it fails the run.
7. Action lines now start `redundant by coverage:` instead of `delete`; update
   anything that parses them. The JSON report's `exempt` values are still the
   reasons; kinds are in `exempt_kind`.
