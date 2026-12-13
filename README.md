# pyteastrainer

A pytest plugin that fails the run when tests add no coverage, are too slow,
or should be one parametrized test, and prints the exact changes that make it
green. The minimal suite is solved exactly as an integer program (HiGHS).

```
pip install pyteastrainer
pytest --strain
```

## Output

```
============================== pyteastrainer: RED ==============================
26 passed tests cover 41 branches; 9 of them (0.01 s of 0.02 s) cover all of it (1 exempt). To make teastrainer green:
  delete tests/test_cart.py::test_total_adds_shipping_under_100: same branches as tests/test_cart.py::test_total_with_shipping_medium
  delete tests/test_cart.py::test_coupon_is_stored: every branch it reaches is reached by tests/test_cart.py::test_pct_coupon
  drop cases [0-1.0], [1--1.0] from the parametrize of tests/test_cart.py::test_add_rejects: ...
  parametrize: merge tests/test_cart.py::test_abs_coupon_floors_at_zero, test_pct_coupon into one test:
      @pytest.mark.parametrize('p0, p1, p2', [(2.0, 'FIVEOFF', 5.0), (200.0, 'TEN', 180.0)], ids=[...])
      def test_abs_coupon_floors_at_zero(p0, p1, p2):
          ...
Removing these leaves a suite with the same coverage, 9 tests, 0.01 s, that teastrainer passes.
```

Apply every action and rerun. Before deleting a test, move any input or
assertion it checks that the named test does not into that test, as another
row of a table it checks. `@pytest.mark.strain_exempt(reason="...")` keeps a
test whose subject coverage cannot measure, such as a test that reads source;
another input through the same branches is a row, never an exemption
([docs/adopting.md](docs/adopting.md#inputs-are-rows-not-exemptions)).
`cd demo && pytest --strain` reproduces the full output.

## Options

| Option (ini) | Default | Meaning |
|---|---|---|
| `--strain` | off | Record per-test coverage and gate |
| `--strain-source PATH` (`strain_source`) | rootdir minus tests | Production code to measure |
| `--strain-lines` (`strain_lines`) | branches | Measure lines instead of branch arcs |
| `--strain-order` (`strain_order`) | `count,time` | Fewest tests then least runtime, or `time,count` |
| `--strain-max-time S` (`strain_max_time`) | off | Tests slower than S are RED |
| `--strain-parametrize` (`strain_parametrize`) | `fail` | Parametrize merge suggestions: `fail`, `warn`, `off` |
| `--strain-baseline FILE` (`strain_baseline`) | none | Accepted findings; only new ones fail |
| `--strain-update-baseline` | | Write current findings to the baseline |
| `--strain-time-limit S` (`strain_time_limit`) | 60 | HiGHS seconds per solver stage |
| `--strain-report FILE` (`strain_report`) | none | JSON report |
| `--strain-show N` / `--strain-show-slow N` | 20 / 3 | Action lines / advisory speed lines |
| `--strain-warn-only` | | Report without changing the exit status |
| `--strain-select` | | Run only the minimal suite of the last recording |
| `--strain-select-coverage F` (`strain_select_coverage`) | 1 | With select: least runtime reaching coverage fraction F |
| `--strain-record FILE` (`strain_record`) | none | Write this shard's outcomes for a later merge; does not gate |
| `--strain-merge GLOB` | none | Gate on shard records and `--strain-data` instead of this run |
| `--strain-data FILE` (`strain_data`) | `.coverage` | Combined coverage database for `--strain-merge` |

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
- [docs/adopting.md](docs/adopting.md): gating an existing suite: stable per-test coverage, triage, inputs as rows rather than exemptions, baseline
- [docs/sharding.md](docs/sharding.md): recording shards (pytest-split) and gating once over all of them
- [docs/releasing.md](docs/releasing.md)

## Development

```
pip install -e .[test]
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 pytest -n auto --cov
black --check . && pylint pyteastrainer tests
```
