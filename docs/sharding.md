# Gating a sharded suite

A shard, such as one pytest-split group, runs part of the suite. It cannot be
gated alone: the tests that make one of its tests redundant may run in another
shard, and a baseline written for the whole suite reports its other shards'
entries as fixed. Record every shard, then gate once over all of them.

## Commands

Each shard records outcomes and coverage, and does not gate:

```
COVERAGE_FILE=.coverage.group-$G pytest -n auto \
  --cov=SRC --cov-branch --cov-context=test \
  --splits $N --group $G --strain-record=strain/group-$G.json
```

Keep `.coverage.group-$G` and `strain/group-$G.json` from every shard as job
artifacts. Then gate in one job, from a checkout of the same commit:

```
coverage combine .coverage.group-*
pytest --no-cov --strain --strain-merge='strain/group-*.json' --collect-only -q
```

`--strain-data=FILE` names the combined database when it is not `.coverage`.
Write path options with `=`. pytest picks the rootdir and config file from
the path-like words on the command line before plugins parse their options, so
`--strain-data /shards/.coverage` roots the run at `/` and loses the project's
configuration, baseline included. pyteastrainer refuses a path given that way
when it lies outside the directory pytest runs in.

Every gate option (`strain_baseline`, `--strain-report`, `strain_parametrize`)
applies to the merge run. The merge run collects only to load the
configuration and read test source for duplicate and parametrize detection, so
it needs the test files but runs nothing.

## pytest-split

- `--strain` under `--splits` is a usage error; use `--strain-record` there.
- Each record stores its `--splits` and `--group`. The merge refuses records
  with a missing or repeated group, mixed `--splits`, or a mix of split and
  unsplit records, so a lost artifact cannot quietly weaken the gate.
- pytest-split assigns tests, not files, to groups, so a module- or
  session-scoped fixture runs in every group that holds one of its users.
  pyteastrainer records each shared fixture instance in its own context and
  credits it to every test that uses it, so `coverage combine` merges a
  fixture's contexts from all groups and the verdict does not depend on the
  split.
- Rewriting `.test_durations` moves tests between groups. The verdict must not
  change when it does; if it does, some coverage is credited by order rather
  than by test. Check with the steps in
  [adopting.md](adopting.md#2-make-what-a-test-reaches-a-property-of-the-test):
  lazy imports, caches and once-only flags are credited to the first test in
  each process whatever the sharding.

## Requirements on the shards

- Record through pytest-cov with `--cov-context=test`; `--strain-record`
  refuses to run without it.
- Run every shard from the same checkout path, or map paths with
  `[tool.coverage.paths]`, so `coverage combine` sees one file per module.
- Start each shard without a stale `.coverage*`: combining an old run's data
  credits arcs to tests that no longer reach them.
- A test that fails in any shard is left out of the merged gate. Gate only
  when every shard passed.
- Durations come from each shard's runner. Equal-coverage tests are told apart
  by runtime, so slower runners can change which one a fresh recording keeps.
  Write the baseline from the merge run with `--strain-update-baseline`, not
  from a separate unsharded run.
