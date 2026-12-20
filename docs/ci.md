# Audit GitHub Actions runtimes

Install Pyteastrainer and authenticate the GitHub CLI with read access to the repositories and their Actions runs. Run from any directory. No repository checkout is required.

```bash
python -m pyteastrainer.ci OWNER --top 5 --samples 5 --report audit.json
python -m pyteastrainer.ci OWNER --since 2026-01-01 --logs 50 \
  --test-step 'engine:Run oracle*' --mixed-step 'client:Integration*' \
  --build-step '*:Build test image' --other-step '*:Validate test data'
```

The owner can be an organization or a user. The default window starts 29 UTC dates before today. For each repository, workflow path and event, the audit samples up to five recent successful first attempts. Pull requests and default branch pushes are separate. Cancelled runs, failed runs, reruns and scheduled jobs are excluded. Sparse samples can be volatile. Each ranking shows each repository once, using its highest median for that metric.

Workflow time runs from start to last update. Step times use successful step labels and timestamps. The test column combines test-labelled intervals and any observed pytest intervals. Labels are estimates. Wrappers can include builds, retries or startup. Overrides are repeatable, case-sensitive shell globs over `repository:step name`. Precedence follows test, build, mixed, other. Unrecognized steps stay in JSON. Parallel intervals count once per category. Categories can overlap and their medians need not sum to the total.

The example is closest to the median test time, breaking ties by elapsed time. Suggestions inspect the last finishing job in that example. Check the linked timeline for dependencies and parallel work before predicting savings.

## Diagnose a slow suite

* Use `--logs JOBS` to read up to that many longest successful jobs across the sample. The default reads metadata only. The pytest median covers only runs with observed timings and can be biased toward slow jobs. A missing summary gives no evidence about runner time. Intervals are inferred from summary timestamps and clipped to job bounds. Buffered logs can distort them.
* Add `pytest --durations=20` to CI to distinguish fixture setup, calls and cleanup. Inspect expensive setup for safe fixture reuse. Run `pytest --strain --strain-compute` to review repeated computation before consolidating cases. See [review](review.md) and [sharding](sharding.md).
* Split image builds, setup and test execution into named steps. Time attempts inside retry wrappers separately.

JSON includes both ranked example URL lists, workflow medians, runs, jobs, steps and available pytest timings. Treat it as private. Repository and step names, commit IDs, links and test identifiers may be sensitive. Raw logs and pytest parameter values from duration rows are discarded. Each log read is limited to 30 seconds, 64 MiB and 256 summaries. Keep up to 20 duration rows per summary.

API requests use four workers and pagination. Narrow the date range to reduce API use. Exit code 2 indicates invalid arguments or incomplete collection, including access failures and GitHub's filtered run limit. Check warnings and the JSON errors field before using a partial report.
