"""Command-line and ini options, and the checks made on them before a run."""

from __future__ import annotations

import glob
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import pytest

BASELINE_KEYS = ("accepted", "slow")


VALUED = {
    "summary": (str, None, "FILE", "Write an advisory Markdown summary."),
    "compute_budget": (
        float,
        300.0,
        "SECONDS",
        "Planning and replay wall time budget.",
    ),
    "pysayme": (str, None, "FILE", "Join a PySayMe cross-test JSON report."),
    "order": (
        str,
        "count,time",
        "ORDER",
        "Objectives in order: count,time or time,count.",
    ),
    "time_limit": (float, 60.0, "SECONDS", "HiGHS time limit per solver stage."),
    "baseline": (str, None, "FILE", "JSON ratchet of accepted redundant tests."),
    "report": (str, None, "FILE", "Write the full JSON report here."),
    "show": (int, 20, "N", "Action lines to print."),
    "show_slow": (int, 3, "N", "Slowest minimal-suite tests to print (advisory)."),
    "max_time": (
        float,
        None,
        "SECONDS",
        "Fail on tests slower than this; the cover avoids them where it can.",
    ),
    "parametrize": (
        str,
        "fail",
        "MODE",
        "Same-shape test functions: fail, warn or off.",
    ),
    "select_coverage": (
        float,
        1.0,
        "F",
        "With --strain-select, least-runtime subset reaching this coverage fraction.",
    ),
    "cases": (
        str,
        "case",
        "MODE",
        "What one row is: case (each parametrize case) or function (all its cases).",
    ),
    "max_exempt": (int, None, "N", "Fail when more than N tests are strain_exempt."),
    "seed": (
        int,
        None,
        "N",
        "Seed random and numpy.random from N and the test id before each test.",
    ),
    "record": (
        str,
        None,
        "FILE",
        "Write this run's outcomes for a later --strain-merge (one CI shard).",
    ),
    "data": (
        str,
        ".coverage",
        "FILE",
        "With --strain-merge, the combined coverage database to gate on.",
    ),
}


FLAGS = {
    "-compute": "Replay selected tests under PySayMe for an advisory report.",
    "": "Record per-test coverage and fail when tests add no coverage.",
    "-lines": "Measure lines instead of branch arcs (own tracer only).",
    "-update-baseline": "Write the current drop list to the baseline; never fails.",
    "-warn-only": "Report but never change the exit status.",
    "-strict-baseline": "Fail on baseline entries that are fixed or no longer exist.",
    "-select": "Deselect tests outside the optimal suite of the last --strain recording.",
}


PATH_OPTIONS = {"--strain-merge", "--strain-source"} | {
    "--strain-" + name.replace("_", "-")
    for name, (_, _, metavar, _) in VALUED.items()
    if metavar == "FILE"
}


def check_spaced_paths(config: pytest.Config) -> None:
    """pytest finds the rootdir and config file from the path-like words on the command
    line before plugins parse their options, so ``--strain-data /elsewhere/.coverage``
    roots the run at a common ancestor and loses the project's configuration."""
    args = [str(a) for a in config.invocation_params.args]
    here = config.invocation_params.dir.resolve()
    for opt, value in zip(args, args[1:]):
        path = (here / value).resolve()
        if opt in PATH_OPTIONS and path.exists() and not path.is_relative_to(here):
            raise pytest.UsageError(
                f"pyteastrainer: write {opt}={value}. pytest reads '{opt} {value}' "
                f"as a test path when it picks the rootdir and config file, so this "
                f"run is rooted at {config.rootpath}"
            )


def pytest_addoption(parser: pytest.Parser) -> None:
    g = parser.getgroup("pyteastrainer", "minimal-suite gate")
    for name, text in FLAGS.items():
        g.addoption(f"--strain{name}", action="store_true", default=False, help=text)
    g.addoption(
        "--strain-compute-include",
        action="append",
        default=[],
        metavar="GLOB",
        help="Limit replay to matching pytest node IDs (repeatable).",
    )
    g.addoption(
        "--strain-source",
        action="append",
        default=None,
        metavar="PATH",
        help="Production source to measure (repeatable). Default: rootdir minus tests.",
    )
    for name, (kind, default, metavar, text) in VALUED.items():
        g.addoption(
            "--strain-" + name.replace("_", "-"),
            type=kind,
            default=None,
            metavar=metavar,
            help=text if default is None else f"{text} Default: {default}.",
        )
        parser.addini("strain_" + name, default="", help=text)
    g.addoption(
        "--strain-merge",
        action="append",
        default=None,
        metavar="GLOB",
        help="Gate on these --strain-record files and --strain-data instead of this run.",
    )
    g.addoption(
        "--strain-axis",
        action="append",
        default=None,
        metavar="NAME",
        help="Parametrize argument or fixture whose values coverage cannot tell "
        "apart (repeatable); cases differing only in it are one row.",
    )
    parser.addini("strain_source", type="linelist", help="Production source paths.")
    parser.addini("strain_lines", type="bool", default=False, help=FLAGS["-lines"])
    parser.addini(
        "strain_strict_baseline",
        type="bool",
        default=False,
        help=FLAGS["-strict-baseline"],
    )
    parser.addini(
        "strain_axes",
        type="linelist",
        help="Parametrize arguments or fixtures whose values coverage cannot tell apart.",
    )
    parser.addini(
        "strain_isolate",
        type="linelist",
        help="Packages to import whole at collection and whose caches to clear "
        "before each test.",
    )


def _opt(config: pytest.Config, name: str):
    kind, default, _, _ = VALUED[name]
    cli = config.getoption("--strain-" + name.replace("_", "-"))
    if cli is not None:
        return cli
    raw = config.getini("strain_" + name)
    return kind(raw) if raw not in ("", None) else default


def _resolve(config: pytest.Config, p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else config.rootpath / path


def _axes(config: pytest.Config) -> List[str]:
    return sorted(
        set(config.getoption("--strain-axis") or ()) | set(config.getini("strain_axes"))
    )


def _split(config: pytest.Config) -> Optional[Dict[str, int]]:
    """pytest-split's ``--splits``/``--group`` when this run is one group of a split."""
    splits = getattr(config.option, "splits", None)
    group = getattr(config.option, "group", None)
    return None if not splits else {"splits": int(splits), "group": int(group or 0)}


def check_splits(records: Dict[Path, dict]) -> None:
    """Records must share one row unit, and those of a pytest-split run must hold
    every group of one split exactly once."""
    units = {
        (d.get("cases", "case"), tuple(d.get("axes", ()))) for d in records.values()
    }
    if len(units) > 1:
        raise pytest.UsageError(
            "--strain-merge: records were written with different strain_cases or "
            "strain_axes: " + ", ".join(f"{c} {list(a)}" for c, a in sorted(units))
        )
    split = {p: d.get("split") for p, d in records.items()}
    if not any(split.values()):
        return
    if not all(split.values()) or len({s["splits"] for s in split.values()}) > 1:
        raise pytest.UsageError(
            "--strain-merge: records mix pytest-split runs with different --splits "
            "or unsplit runs: " + ", ".join(f"{p.name}: {s}" for p, s in split.items())
        )
    n = next(iter(split.values()))["splits"]
    groups = Counter(s["group"] for s in split.values())
    missing = sorted(set(range(1, n + 1)) - set(groups))
    twice = sorted(g for g, c in groups.items() if c > 1)
    if missing or twice:
        raise pytest.UsageError(
            f"--strain-merge: pytest-split --splits {n} needs one record per group; "
            f"missing groups {missing}, repeated groups {twice}"
        )


def merge_paths(config: pytest.Config) -> List[Path]:
    """Record files named by ``--strain-merge`` globs, resolved against the rootdir."""
    found = {
        Path(p)
        for pattern in config.getoption("--strain-merge") or ()
        for p in glob.glob(str(_resolve(config, pattern)))
    }
    return sorted(found)
