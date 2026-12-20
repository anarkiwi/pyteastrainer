# Review repeated work

Run the gate with `--strain-report strain-report.json`. The same coverage
recording supports both the configured gate and an advisory view of individual
cases. With `--strain-cases=function`, the gate still judges the union of a
function's cases. The advisory view folds only the configured axes. Its
findings do not count against a baseline.

* `case_overlaps` lists equal and strictly contained coverage within each
  parametrized function, ordered by observed duration. Each row names one
  witness, the raw member IDs and the parameters that differ or could not be
  compared. A witness may itself have a larger witness.
* `case_rows` expands folded axis rows for mutation checks.
* `assertions` maps functions to fingerprints of assertion expressions and
  recognized check calls, including exception names, constants and tolerances.
  These describe source. Runtime values and helper implementations can differ.
  Empty lists supply no equivalence evidence.

To check a case against its witness, pass the case's exact node ID.

```
python -m pyteastrainer.mutate strain-report.json --test 'tests/test_mod.py::test_limit[1]'
```

## Join PySayMe traces

Use PySayMe 0.13 or newer. Record a representative selection in the same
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
matched rows. `coverage_overlap` is the size of their intersection divided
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
