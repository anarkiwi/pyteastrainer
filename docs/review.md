# Review repeated work

Run the gate with `--strain-report strain-report.json`. The same coverage
recording supports both the configured gate and an advisory view of individual
cases. With `--strain-cases=function`, the gate still judges the union of a
function's cases. The advisory view folds only the configured axes. Its
findings do not count against a baseline.

* `case_groups` lists each maximal coverage representative with its equal
  and subset cases, ordered by the combined observed duration of the other
  cases. The representative has the largest number of distinct coverage
  columns among supersets, with ties broken by node ID. A representative
  never points to another case in this analysis. The gate independently
  decides which whole functions to keep. `computation_partitions` groups
  members by the indices of their shared operations in `computations`.
* `case_overlaps` lists equal and strictly contained coverage within each
  parametrized function, ordered by observed duration. Each row names one
  witness, the raw member IDs and separate lists of differing and
  unknown parameters. PySayMe fingerprints values at setup before the test runs.
  Unsupported values remain unknown. A missing parameter name on one side is a
  difference in the parameter set.
* `case_rows` expands folded axis rows for mutation checks. `folded_parameters`
  lists parameters varying inside each row. A parameter with the same set of
  values on both sides of a comparison stays out of `differing_parameters`.
* `assertions` maps functions to fingerprints of assertion expressions and
  recognized check calls, including exception names, constants and tolerances.
  These describe source. Runtime values and helper implementations can differ.
  Empty lists supply no equivalence evidence.

To check a case against its witness, pass the case's exact node ID.

```
python -m pyteastrainer.mutate strain-report.json --test 'tests/test_mod.py::test_limit[1]'
```

## Automatically trace selected tests

```bash
pytest --strain --strain-compute --strain-cases=function \
  --strain-compute-budget=300 --strain-summary=review.md
```

This runs selected **passing tests again**, once for helper discovery and once
for tracing. Use it on tests that are safe to repeat, including their setup and
teardown. Restrict replay with repeated `--strain-compute-include='tests/test_fft.py::*'`
options. Globs match full pytest node IDs. The gate still measures the original run.
Automatic mode writes `strain-report.json` unless `--strain-report` names another file.
To include the Markdown in a GitHub Actions job summary, run
`cat review.md >> "$GITHUB_STEP_SUMMARY"` after pytest.

The planner considers each case with its representative, each gate finding
with its witnesses and the two slowest passing tests per module. It chooses
the cheapest eligible member of a folded row. A sparse mixed integer program
maximizes the number of complete pairs under the budget, then minimizes
estimated cost. Each selected test costs twice its observed duration, even
when it belongs to multiple pairs. The solver time limit also applies.
Startup, fixture changes and instrumentation add overhead. A deadline bounds
the replay. Check `replay.complete`, `diagnostics`, `optimal`, `selected`
and `covered_pairs` before interpreting an empty result.

Replays run sequentially with separate output and cache paths. They omit
pytest addopts, coverage and xdist. Tests that depend on those options may
require a separate manual trace. The `replay.discovery` entries rank repeated
helper and resource calls. A resource fingerprint identifies the arguments
of a read or parse. File contents can change between reads.
For exact computations `fixture_scope` suggests the narrowest common class,
module or session. Check fixture dependencies, object mutation, worker
replication and cleanup before sharing data. Reviewing a common helper
does not establish that it is pure.

## Join PySayMe traces

Pyteastrainer requires PySayMe 0.14 or newer. Record a representative selection in the same
checkout and environment as the coverage run. Select pure helpers with
`trace-pure` or `PYSAYME_TRACE_PURE`. A trace digests array data, so measure
ordinary durations in a separate run.

```
pytest --pysayme-trace-only --pysayme-trace-result judgement.json
python -m pysayme.trace report .pysayme/trace.jsonl --cross-tests --json > groups.json
pytest --strain --strain-cases=function --strain-pysayme groups.json --strain-report strain-report.json
```

The `computations` list ranks groups by estimated savings. It keeps groups
matching at least two distinct covered rows by pytest node ID. The original
`scopes` and timing fields describe the entire group. `consumers` lists
matched rows. `skipped_computations` counts groups that collapsed to one row
through axis folding and groups with too few matched consumers. The Markdown
table combines operations with the same recommendation, differing argument and
fixture scope. It shows the largest individual saving for each combination.
`coverage_overlap` is the size of their intersection divided
by the size of their union, counting original branches or lines.

| Recommendation | Review |
|---|---|
| `inspect_inputs` | Check the differing argument. Independent seeds may be intentional. |
| `share_setup` | Consider a fixture if the shared data can be kept immutable. Preserve distinct checks. |
| `verify_consolidation` | Equal coverage, identical check source and no known parameter differences. Inspect inputs, side effects and mutation evidence before combining. |

Timings can overlap. Avoid summing them. To model verified fixture costs,
call `pyteastrainer.cover.shared_cover(matrix, [(seconds, consumer_ids), ...])`
with **exclusive** durations in `matrix.cost`. Each group incurs its fee once
if any consumer is selected. Supply separate groups for independent worker
instances. The solver minimizes time, then test count, preserving coverage and
forced tests. The gate continues to use its configured objectives.
