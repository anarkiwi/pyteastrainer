"""Rank GitHub Actions workflow and test runtimes by repository."""

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from fnmatch import fnmatchcase
from pathlib import Path
from statistics import median

from . import ci_logs, github

_TEST = re.compile(
    r"\b(?:pytest|ctest|unittest|tox|e2e|tests?|testing|specs?|rspec|nextest)\b",
    re.I,
)
_BUILD = re.compile(r"\b(?:build|buildx|compile|compilation|publish|packaging)\b", re.I)
_SETUP = re.compile(
    r"\b(?:install|setup|set up|checkout|cache|download|dependencies|deps|restore)\b",
    re.I,
)
_CHECK = re.compile(r"\b(?:lint|format|pylint|ruff|mypy|black|shellcheck)\b", re.I)
_METRICS = ("elapsed", "test", "build", "setup", "mixed", "pytest")


def _stamp(value):
    return datetime.fromisoformat(value).timestamp()


def duration(intervals):
    """Union length counts concurrent matrix work once."""
    total = 0.0
    last = float("-inf")
    for start, end in sorted(intervals):
        total += max(0, end - max(start, last))
        last = max(last, end)
    return total


def classify(repo, name, overrides):
    """Classify explicit step labels, independently of the enclosing job."""
    for kind, patterns in overrides.items():
        if any(fnmatchcase(f"{repo}:{name}", p) for p in patterns):
            return kind
    if name.startswith(("Post ", "Complete job", "Run test -")):
        return "other"
    if name.startswith(("Run actions/", "Set up ", "Run docker/setup-")):
        return "setup"
    if name.startswith(("Run docker/build-", "Build ")) or re.search(
        r"\bdocker build[x ]", name
    ):
        return (
            "mixed"
            if re.search(
                r"(?:\band|\bthen|&&|\+)\s+(?:run )?(?:pytest|tests?|e2e)\b", name, re.I
            )
            else "build"
        )
    if re.match(
        r"^(?:Run )?(?:(?:pip3?|uv pip|npm|apt|apt-get|go) )?install\b", name, re.I
    ):
        return "mixed" if "&&" in name and _TEST.search(name) else "setup"
    return _label(name)


def _label(name):
    test, build, setup = (_TEST.search(name), _BUILD.search(name), _SETUP.search(name))
    if test and (build or setup or _CHECK.search(name)):
        return "mixed"
    if build:
        return "build"
    if setup:
        return "setup"
    return "test" if test and not _CHECK.search(name) else "other"


def measure(owner, run, overrides):
    """Account for each job and preserve representative step evidence."""
    spans = defaultdict(list)
    jobs = []
    base = f"https://github.com/{owner}/{run['repo']}/actions/runs/{run['id']}"
    for job in run["jobs"]:
        if (
            not job.get("completed_at")
            or not job.get("started_at")
            or job["conclusion"] == "skipped"
        ):
            continue
        start, end = map(_stamp, [job["started_at"], job["completed_at"]])
        steps = []
        local = defaultdict(list)
        observed = []
        for timing in job.get("pytest", []):
            finish = _stamp(timing["ended_at"])
            begin = max(start, finish - timing["seconds"])
            stop = min(end, finish)
            if begin < stop:
                observed.append((begin, stop))
        for step in job.get("steps") or []:
            if (
                step["conclusion"] != "success"
                or not step["started_at"]
                or not step["completed_at"]
            ):
                continue
            a, b = map(_stamp, [step["started_at"], step["completed_at"]])
            kind = classify(run["repo"], step["name"], overrides)
            local[kind].append((a, b))
            steps.append({"name": step["name"], "kind": kind, "seconds": b - a})
        local["test"].extend(observed)
        local["pytest"].extend(observed)
        for kind, intervals in local.items():
            spans[kind].extend(intervals)
        jobs.append(
            {
                "name": job["name"],
                "url": f"{base}/job/{job['id']}",
                "elapsed": end - start,
                **{key: duration(local[key]) for key in _METRICS if key != "elapsed"},
                "logs_requested": "pytest" in job,
                "finished": end,
                "steps": steps,
                "sessions": job.get("pytest", []),
            }
        )
    totals = {key: duration(spans[key]) for key in _METRICS if key != "elapsed"}
    return dict(
        totals,
        elapsed=_stamp(run["updated_at"]) - _stamp(run["run_started_at"]),
        url=base,
        sha=run.get("head_sha"),
        jobs=jobs,
    )


def advice(sample):
    """Triage by direct timing evidence, keeping unknown work visible."""
    jobs = sample["jobs"]
    if not jobs:
        return "No timed jobs. Check Actions read access and retention."
    last = max(jobs, key=lambda j: j["finished"])
    if last["build"] > last["test"]:
        return f"Inspect build layers and cache hits in {last['name']} before tuning tests."
    if last["mixed"] > last["test"]:
        return "Split combined build and test steps or collect pytest summaries."
    if last["setup"] > last["test"]:
        return f"Inspect dependency installation and cache reuse in {last['name']}."
    if not last["test"]:
        return (
            f"{last['name']} finished after the tests. Inspect its steps first."
            if sample["test"]
            else "Name test steps explicitly or map them with --test-step."
        )
    return _test_advice(last)


def _test_advice(last):
    sessions = last["sessions"]
    slow = [row for session in sessions for row in session["slow"]]
    if slow:
        row = max(slow, key=lambda v: v["seconds"])
        action = {
            "setup": "Inspect fixture reuse",
            "call": "Profile the test body",
            "teardown": "Inspect fixture cleanup",
        }[row["phase"]]
        return f"{action} in {row['nodeid']} ({row['seconds']:.2f}s)."
    if sessions or any("pytest" in s["name"].lower() for s in last["steps"]):
        return (
            "Use pytest --durations=20 and --strain --strain-compute on slow modules."
        )
    return "Time the test runner's phases separately, including any container startup."


def analyze(owner, snapshot, overrides):
    by_workflow = defaultdict(list)
    for run in snapshot["runs"]:
        key = (run["repo"], run["path"], run["event"])
        by_workflow[key].append(measure(owner, run, overrides))
    result = []
    for (repo, path, event), runs in sorted(by_workflow.items()):
        metrics = {k: median(r[k] for r in runs) for k in _METRICS}
        timings = [r["pytest"] for r in runs if r["pytest"]]
        metrics["pytest"] = median(timings) if timings else None
        sample = min(
            runs,
            key=lambda r, target=metrics: (
                abs(r["test"] - target["test"]),
                abs(r["elapsed"] - target["elapsed"]),
            ),
        )
        result.append(
            dict(
                metrics,
                repo=repo,
                path=path,
                event=event,
                runs=runs,
                example=sample["url"],
                suggestion=advice(sample),
                observed_runs=len(timings),
            )
        )
    return {
        "owner": owner,
        "repositories": snapshot["repositories"],
        "errors": snapshot["errors"],
        "sampled": len(snapshot["runs"]),
        "workflows": result,
    }


def ranking(report, metric, top):
    best = {}
    for item in sorted(
        report["workflows"], key=lambda w: (-w[metric], -len(w["runs"]), w["repo"])
    ):
        if item[metric] > 0:
            best.setdefault(item["repo"], item)
    return list(best.values())[:top]


def render(report, top):
    lines = [
        f"{report['owner']} • {report['repositories']} repositories • "
        f"{report['sampled']} sampled runs"
    ]
    for metric, title in (("elapsed", "Workflow"), ("test", "Test steps")):
        lines.extend(
            [
                "",
                f"{title} • median minutes, parallel intervals counted once",
                "    Total    Test   Build   Setup   Mixed   N   Repository / workflow / event",
            ]
        )
        for w in ranking(report, metric, top):
            values = "".join(
                f"{w[k]/60:8.2f}"
                for k in ("elapsed", "test", "build", "setup", "mixed")
            )
            lines.append(
                f" {values} {len(w['runs']):3}   {w['repo']} / {w['path']} / {w['event']}"
            )
            example = next(run for run in w["runs"] if run["url"] == w["example"])
            if w["observed_runs"]:
                lines.append(
                    f"    Pytest median {w['pytest']/60:.2f} min"
                    f" across {w['observed_runs']} runs with summaries"
                )
            if example["pytest"]:
                lines.append(
                    f"    Example pytest runtime {example['pytest']/60:.2f} min"
                )
            lines.append(f"    {w['suggestion']} {w['example']}")
    for message in report["errors"]:
        lines.append(f"Warning: {message}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, prog="python -m pyteastrainer.ci"
    )
    parser.add_argument(
        "owner", help="GitHub organization or user accessible through gh"
    )
    parser.add_argument(
        "--since",
        type=date.fromisoformat,
        default=datetime.now(UTC).date() - timedelta(days=29),
    )
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument(
        "--logs",
        type=int,
        default=0,
        metavar="JOBS",
        help="Read pytest summaries for up to JOBS longest jobs",
    )
    parser.add_argument("--report", type=Path)
    for kind in ("test", "build", "mixed", "other"):
        parser.add_argument(
            f"--{kind}-step", action="append", default=[], metavar="REPO:STEP_GLOB"
        )
    args = parser.parse_args(argv)
    if (
        not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]*", args.owner)
        or min(args.samples, args.top) < 1
        or args.logs < 0
    ):
        parser.error(
            "provide a valid owner, positive samples and top, and nonnegative logs"
        )
    overrides = {
        k: getattr(args, k + "_step") for k in ("test", "build", "mixed", "other")
    }
    snapshot = github.collect(args.owner, args.since.isoformat(), args.samples)
    if args.logs:
        candidates = [
            (r, j)
            for r in snapshot["runs"]
            for j in r["jobs"]
            if j["conclusion"] == "success" and j["completed_at"] and j["started_at"]
        ]
        candidates.sort(
            key=lambda p: _stamp(p[1]["started_at"]) - _stamp(p[1]["completed_at"])
        )
        chosen = [{"repo": r["repo"], "jobs": [j]} for r, j in candidates[: args.logs]]
        snapshot["errors"].extend(ci_logs.collect_logs(args.owner, chosen))
    report = analyze(args.owner, snapshot, overrides)
    report.update(
        since=args.since.isoformat(),
        samples=args.samples,
        overrides=overrides,
        logs=args.logs,
        rankings={
            key: [w["example"] for w in ranking(report, key, args.top)]
            for key in ("elapsed", "test")
        },
    )
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(re.sub(r"[\x00-\x09\x0b-\x1f\x7f-\x9f]", "", render(report, args.top)))
    return 2 if report["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
