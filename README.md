# pyteastrainer

A pytest plugin that fails the run when tests add no coverage, are too slow,
or should be one parametrized test, and prints the exact changes that make it
green. The minimal suite is solved exactly as an integer program (HiGHS).

```
pip install pyteastrainer
pytest --strain
```

## Audit GitHub Actions

`python -m pyteastrainer.ci OWNER --top 5 --report ci.json` ranks workflows and test time using authenticated `gh`. See [CI audit](docs/ci.md) for log analysis and step mappings.

## Review repeated work

```bash
pytest --strain --strain-compute --strain-summary=review.md
```

[Plan a bounded PySayMe replay](docs/review.md) and inspect shared setup,
case groups and parameter differences in `strain-report.json`.

## Output

```
============================== pyteastrainer: RED ==============================
26 passed tests cover 41 branches; 9 of them (0.01 s of 0.02 s) cover all of it (1 exempt, 4%). To make teastrainer green:
  redundant by coverage: tests/test_cart.py::test_total_adds_shipping_under_100: same branches as tests/test_cart.py::test_total_with_shipping_medium; fold what it asserts into tests/test_cart.py::test_total_with_shipping_medium, then delete it
  redundant by coverage: tests/test_cart.py::test_unknown_coupon (duplicate of tests/test_cart.py::test_bad_coupon_rejected); delete it
  drop cases [0-1.0], [1--5.0] from the parametrize of tests/test_cart.py::test_add_rejects: ...
  parametrize: merge tests/test_cart.py::test_abs_coupon_floors_at_zero, test_pct_coupon into one test:
      @pytest.mark.parametrize('p0, p1, p2', [(2.0, 'FIVEOFF', 5.0), (200.0, 'TEN', 180.0)], ids=[...])
      def test_abs_coupon_floors_at_zero(p0, p1, p2):
          ...
Removing these leaves a suite with the same coverage, 9 tests, 0.01 s, that teastrainer passes.
```

Apply every action and rerun; `cd demo && pytest --strain` reproduces the full
output. Coverage cannot see what a test asserts, so a finding says a test is
redundant *by coverage*: fold each input or assertion the named test lacks
into it before deleting anything. The cover prefers tests that assert over
tests that only run code, and among covers of one size the tests that assert
most.

## Rows and exemptions

| Situation | Answer |
|---|---|
| Parametrize cases are rows of one table (vectors, one case per rule) | `strain_cases = function`: a function is judged whole |
| Cases differ only in a backend or device fixture | `strain_axes = backend`: those cases are one row |
| Same branches, another input or expected value | another row of the test that reaches them |
| The subject is not measured (subprocess, script, JIT) | measure it; else `strain_exempt(kind="outside", path=...)` |
| The test reads source, docs or data tables | `strain_exempt(kind="source", ...)` |
| The test holds two implementations equal | `strain_exempt(kind="differential", ...)` |
| A boundary, absence or rate that cannot be a row | `strain_exempt(kind="value", ...)` |

`@pytest.mark.strain_exempt(kind=..., reason=...)` keeps a test other tests
make redundant. The gate fails a mark with no kind or reason, a `value` or
`differential` test that asserts nothing, an `outside` path that is missing or
measured, a mark the test does not need, an exempt test the baseline does not
record, and more exempt tests than `strain_max_exempt`.
`python -m pyteastrainer.mutate` checks that a `value` or `differential` test
fails on a source change the tests covering it pass. See
[docs/adopting.md](docs/adopting.md#rows-first-exemptions-last).

## Options

| Option (ini) | Default | Meaning |
|---|---|---|
| `--strain` | off | Record per-test coverage and gate |
| `--strain-source PATH` (`strain_source`) | rootdir minus tests | Production code to measure |
| `--strain-lines` (`strain_lines`) | branches | Measure lines instead of branch arcs |
| `--strain-cases MODE` (`strain_cases`) | `case` | One row per parametrize `case`, or per `function` |
| `--strain-axis NAME` (`strain_axes`) | none | Parameter or fixture coverage cannot tell apart; its cases are one row |
| `--strain-order` (`strain_order`) | `count,time` | Fewest tests then least runtime, or `time,count` |
| `--strain-max-time S` (`strain_max_time`) | off | Tests slower than S are RED |
| `--strain-max-exempt N` (`strain_max_exempt`) | off | More than N exempt tests are RED |
| `--strain-parametrize` (`strain_parametrize`) | `fail` | Parametrize merge suggestions: `fail`, `warn`, `off` |
| `--strain-baseline FILE` (`strain_baseline`) | none | Accepted findings and exempt tests; only new ones fail |
| `--strain-update-baseline` | | Write current findings and exempt tests to the baseline |
| `--strain-strict-baseline` (`strain_strict_baseline`) | off | Baseline entries that are fixed or gone are RED |
| `--strain-time-limit S` (`strain_time_limit`) | 60 | HiGHS seconds per solver stage |
| `--strain-compute` | off | Replay selected passing tests to discover repeated work |
| `--strain-compute-budget SECONDS` | 300 | Planning and replay budget |
| `--strain-compute-include GLOB` | all | Match pytest node IDs for replay, repeatable |
| `--strain-summary FILE` | none | Write an advisory Markdown summary |
| `--strain-pysayme FILE` | none | Join [cross-test computation groups](docs/review.md) to the JSON report |
| `--strain-report FILE` (`strain_report`) | none | JSON report |
| `--strain-show N` / `--strain-show-slow N` | 20 / 3 | Action lines / advisory speed lines |
| `--strain-warn-only` | | Report without changing the exit status |
| `--strain-select` | | Run only the minimal suite of the last recording |
| `--strain-select-coverage F` (`strain_select_coverage`) | 1 | With select: least runtime reaching coverage fraction F |
| `--strain-record FILE` (`strain_record`) | none | Write this shard's outcomes for a later merge; does not gate |
| `--strain-merge GLOB` | none | Gate on shard records and `--strain-data` instead of this run |
| `--strain-data FILE` (`strain_data`) | `.coverage` | Combined coverage database for `--strain-merge` |
| (`strain_isolate`) | none | Packages to import whole at collection and whose caches to clear before each test |
| `--strain-seed N` (`strain_seed`) | off | Seed `random` and `numpy.random` from N and the test id before each test |

## Tools

```
python -m pyteastrainer.survey . --baseline .strain-baseline.json   # marks and shares, without running tests
python -m pyteastrainer.cover A.db --diff B.db                      # tests whose coverage differs between two runs
python -m pyteastrainer.mutate strain-report.json                   # exempt tests that kill no mutant their rivals pass
python -m pyteastrainer.cover .coverage --junit junit.xml           # offline solve
```

## pytest-cov and xdist

```
pytest -n auto --cov=src --cov-branch --cov-context=test --strain
```

Per-test contexts are required. On Python 3.14 set `COVERAGE_CORE=ctrace`.
Coverage of a fixture wider than function scope is credited to every test that
uses it, so the verdict does not depend on `-n` or test order.

## Sharded CI and pytest-split

Shards record with `--strain-record`; one job combines coverage and gates with
`--strain --strain-merge`. See [docs/sharding.md](docs/sharding.md).

## Docs

- [docs/algorithm.md](docs/algorithm.md): formulations, convergence, parametrize detection, benchmark
- [docs/adopting.md](docs/adopting.md): gating an existing suite: stable per-test coverage, rows, exemption kinds, baseline, upgrading to 0.4
- [docs/sharding.md](docs/sharding.md): recording shards (pytest-split) and gating once over all of them
- [docs/releasing.md](docs/releasing.md)

## Development

```
pip install -e .[test]
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 pytest -n auto --cov
black --check . && pylint pyteastrainer tests
```
