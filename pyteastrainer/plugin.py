"""pytest plugin: fail the run when tests add no coverage, and say which ones to remove.

Records per-test coverage (own tracer, or pytest-cov with ``--cov-context=test``), solves
the exact minimal covering suite with ``cover`` and gates on every test outside it.
"""

from __future__ import annotations

import functools
import glob
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import coverage
import numpy as np
import pytest

from . import __version__, cover
from .fingerprint import clear_cache, fingerprint_for, parametrize_groups

TEST_FILE_OMIT = [
    "*/tests/*",
    "*/test/*",
    "*/test_*.py",
    "*_test.py",
    "*/conftest.py",
    "*/.venv/*",
    "*/venv/*",
    "*/site-packages/*",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "*"),
]
_SELF_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"
NO_COVERAGE = (
    "covers no measured source: add the code it tests to --strain-source / --cov, "
    "or delete it"
)
EXEMPT_HINT = (
    "Before deleting a test, move any input or assertion it checks that the test "
    "named instead does not into that test, as another row of a table it checks. "
    "Another input through the same branches is never a reason for strain_exempt, "
    "which is only for tests whose subject coverage cannot measure "
    "(docs/adopting.md)."
)
NO_REASON = (
    "is marked strain_exempt without a reason: give reason=... or remove the mark"
)

BASELINE_KEYS = ("accepted", "slow")
VALUED = {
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
    "": "Record per-test coverage and fail when tests add no coverage.",
    "-lines": "Measure lines instead of branch arcs (own tracer only).",
    "-update-baseline": "Write the current drop list to the baseline; never fails.",
    "-warn-only": "Report but never change the exit status.",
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
    parser.addini("strain_source", type="linelist", help="Production source paths.")
    parser.addini("strain_lines", type="bool", default=False, help=FLAGS["-lines"])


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


def _looks_like_test_file(path: str) -> bool:
    p = path.replace("\\", "/")
    name = p.rsplit("/", 1)[-1]
    return (
        "/tests/" in p
        or "/test/" in p
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or "/site-packages/" in p
        or p.startswith(_SELF_DIR)
    )


def _s(seconds: float) -> str:
    return f"{seconds:,.2f} s"


def _one(unit: str) -> str:
    return unit[:-2] if unit.endswith("ches") else unit[:-1]


def _n(count: int, unit: str) -> str:
    return f"{count:,} {_one(unit) if count == 1 else unit}"


def _split(config: pytest.Config) -> Optional[Dict[str, int]]:
    """pytest-split's ``--splits``/``--group`` when this run is one group of a split."""
    splits = getattr(config.option, "splits", None)
    group = getattr(config.option, "group", None)
    return None if not splits else {"splits": int(splits), "group": int(group or 0)}


def check_splits(records: Dict[Path, dict]) -> None:
    """Records of a pytest-split run must hold every group of one split exactly once."""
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


def _matrix_path(config: pytest.Config) -> Optional[Path]:
    cache = getattr(config, "cache", None)
    return None if cache is None else cache.mkdir("pyteastrainer") / "matrix.npz"


def _pytest_cov_of(config: pytest.Config) -> Optional[coverage.Coverage]:
    plug = config.pluginmanager.getplugin("_cov")
    return getattr(getattr(plug, "cov_controller", None), "cov", None)


class Recorder:
    """Runs where the tests run. Each shared (non-function) fixture instance records
    into its own ``cover.SHARED`` context, and every report names the instances its
    test uses and its exemption reason, so the controller can credit a shared fixture's
    coverage to every test that uses it rather than to whichever test set it up.
    """

    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        self.own: Optional[coverage.Coverage] = None
        self.current = ""
        self.active: Dict[int, str] = {}

    def _cov(self) -> Optional[coverage.Coverage]:
        if self.own is not None:
            return self.own
        plug = self.config.pluginmanager.getplugin("_cov")
        ctl = getattr(plug, "cov_controller", None)
        return ctl.cov if getattr(ctl, "started", False) else None

    def _switch(self, context: str) -> None:
        cov = self._cov()
        if cov is not None:
            cov.switch_context(context)

    def _enter(self, item: pytest.Item, when: str) -> None:
        self.current = item.nodeid if self.own else f"{item.nodeid}|{when}"
        if self.own is not None:
            self.own.switch_context(self.current)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        self._enter(item, "setup")

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_call(self, item: pytest.Item) -> None:
        self._enter(item, "run")

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_teardown(self, item: pytest.Item) -> None:
        self._enter(item, "teardown")

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_protocol(self):
        try:
            return (yield)
        finally:
            self.current = ""
            if self.own is not None:
                self.own.switch_context("")

    @staticmethod
    def key(fixturedef, request) -> str:
        param = f"[{request.param_index}]" if hasattr(request, "param") else ""
        return f"{request.node.nodeid}::{fixturedef.argname}{param}"

    @pytest.hookimpl(wrapper=True)
    def pytest_fixture_setup(self, fixturedef, request):
        if fixturedef.scope == "function" or not self.current or self._cov() is None:
            return (yield)
        context = cover.SHARED + self.key(fixturedef, request)
        self.active[id(fixturedef)] = context[len(cover.SHARED) :]
        self._switch(context)
        try:
            return (yield)
        finally:
            self._switch(self.current)
            fixturedef.addfinalizer(functools.partial(self._switch, context))

    def pytest_fixture_post_finalizer(self, fixturedef, request) -> None:
        del request
        if self.active.pop(id(fixturedef), None) is not None:
            self._switch(self.current)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call):
        del call
        report = yield
        info = getattr(item, "_fixtureinfo", None)
        defs = getattr(info, "name2fixturedefs", {})
        keys = {
            self.active[id(fd)]
            for name in getattr(item, "fixturenames", ())
            for fd in defs.get(name, ())
            if id(fd) in self.active
        }
        if keys:
            report.strain_fixtures = sorted(keys)
        mark = item.get_closest_marker("strain_exempt")
        if mark is not None:
            reason = mark.kwargs.get("reason", mark.args[0] if mark.args else "")
            report.strain_exempt = str(reason or "")
        return report


class Gate:
    """Controller-side solver and gate; records this run's outcomes, or merges shards'."""

    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        self.cov: Optional[coverage.Coverage] = None
        self.data_file: Optional[Path] = None
        self.source = "pyteastrainer"
        self.durations: Dict[str, float] = defaultdict(float)
        self.passed: set = set()
        self.bad: set = set()
        self.exempt: Dict[str, str] = {}
        self.fixtures: Dict[str, set] = defaultdict(set)
        self.recorder: Optional[Recorder] = None
        self.report: Optional[dict] = None
        self.lines: List[tuple] = []
        self.notes: List[str] = []
        self.red = False

    def _merging(self) -> bool:
        return bool(self.config.getoption("--strain-merge"))

    def _gating(self) -> bool:
        return bool(self.config.getoption("--strain"))

    def _pytest_cov(self) -> Optional[coverage.Coverage]:
        cov = _pytest_cov_of(self.config)
        if cov is None or self._merging():
            return None
        if not (
            self.config.getoption("cov_context", None) == "test"
            or cov.config.dynamic_context
        ):
            raise pytest.UsageError(
                "pyteastrainer: pytest-cov is active but not recording per-test "
                "contexts. Add --cov-context=test (or drop --cov to let "
                "pyteastrainer trace on its own)."
            )
        if dict(cov.sys_info()).get("core") == "SysMonitor":
            raise pytest.UsageError(
                "pyteastrainer: pytest-cov is using coverage's sys.monitoring core, "
                "which cannot record per-test contexts. Set COVERAGE_CORE=ctrace "
                "(or drop --cov to let pyteastrainer trace on its own)."
            )
        return cov

    def pytest_sessionstart(self) -> None:
        clear_cache()
        if self._merging():
            self.source = "merge"
            return
        if self._pytest_cov() is not None:
            self.source = "pytest-cov"
            return
        cache = _matrix_path(self.config)
        folder = cache.parent if cache else Path(tempfile.mkdtemp(prefix="strain-"))
        self.data_file = folder / "coverage.sqlite"
        self.data_file.unlink(missing_ok=True)
        lines = self.config.getoption("--strain-lines") or self.config.getini(
            "strain_lines"
        )
        self.cov = coverage.Coverage(
            data_file=str(self.data_file),
            branch=not lines,
            source=self.config.getoption("--strain-source")
            or self.config.getini("strain_source")
            or [str(self.config.rootpath)],
            omit=TEST_FILE_OMIT,
            config_file=False,
        )
        self.cov.set_option("run:core", "ctrace")
        self.cov.start()
        self.cov.switch_context("")
        if self.recorder is not None:
            self.recorder.own = self.cov

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        nid = report.nodeid
        self.durations[nid] += report.duration
        reason = getattr(report, "strain_exempt", None)
        if reason is not None:
            self.exempt[nid] = reason
        self.fixtures[nid].update(getattr(report, "strain_fixtures", ()))
        if report.failed or report.skipped or hasattr(report, "wasxfail"):
            self.bad.add(nid)
        elif report.when == "call":
            self.passed.add(nid)

    def _data_path(self) -> Optional[Path]:
        if self._merging():
            return _resolve(self.config, _opt(self.config, "data"))
        if self.cov is not None:
            self.cov.stop()
            self.cov.save()
            return self.data_file
        cov = self._pytest_cov()
        return None if cov is None else Path(cov.config.data_file).resolve()

    def _baseline(self) -> Optional[Dict[str, set]]:
        name = _opt(self.config, "baseline")
        if not name:
            return None
        path = _resolve(self.config, name)
        if not path.exists():
            if not self.config.getoption("--strain-update-baseline"):
                self.notes.append(
                    f"baseline {path} does not exist; "
                    "create it with --strain-update-baseline"
                )
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        return {k: set(doc.get(k, [])) for k in BASELINE_KEYS}

    def _write_record(self) -> None:
        path = _resolve(self.config, _opt(self.config, "record"))
        path.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "version": __version__,
            "passed": sorted(self.passed),
            "bad": sorted(self.bad),
            "exempt": dict(sorted(self.exempt.items())),
            "durations": dict(sorted(self.durations.items())),
            "fixtures": {t: sorted(k) for t, k in sorted(self.fixtures.items()) if k},
            "split": _split(self.config),
        }
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        self.notes.append(f"record: {path}")

    def _merge_records(self) -> None:
        paths = merge_paths(self.config)
        records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        self.passed, self.bad, self.exempt = set(), set(), {}
        self.durations, self.fixtures = defaultdict(float), defaultdict(set)
        for doc in records:
            self.passed.update(doc["passed"])
            self.bad.update(doc["bad"])
            self.exempt.update(doc["exempt"])
            for t, d in doc["durations"].items():
                self.durations[t] = max(self.durations[t], d)
            for t, keys in doc["fixtures"].items():
                self.fixtures[t].update(keys)
        self.notes.append(f"merged {len(paths)} records")

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        data = self._data_path()
        if _opt(self.config, "record"):
            self._write_record()
        if self._merging():
            self._merge_records()
        if self._gating():
            self._gate(session, data)

    def _gate(self, session: pytest.Session, path: Optional[Path]) -> None:
        cfg = self.config
        passed = self.passed - self.bad
        if path is None or not path.exists():
            self.notes.append("no coverage data was recorded")
            return
        m = cover.load(
            str(path),
            tests=passed,
            durations=self.durations,
            exempt=self.exempt,
            keep_file=lambda p: not _looks_like_test_file(p),
            root=str(cfg.rootpath) + os.sep,
            shared=self.fixtures,
        )
        baseline = self._baseline()
        base = baseline or {k: set() for k in BASELINE_KEYS}
        limit = _opt(cfg, "max_time")
        slow = m.cost > (np.inf if limit is None else limit)
        sol = cover.min_cover(
            m,
            _opt(cfg, "order").split(","),
            _opt(cfg, "time_limit"),
            (
                np.array([t in base["accepted"] for t in m.tests], bool)
                if baseline
                else None
            ),
            slow,
        )
        kept = sol.selected
        no_cov = sorted(passed - set(m.tests) - set(self.exempt))
        actions = (
            self._actions(m, kept, slow, limit, passed)
            + [
                {
                    "nodeid": t,
                    "kind": "no_coverage",
                    "action": f"{t} {NO_COVERAGE}",
                    "because_of": [],
                    "elements": 0,
                }
                for t in no_cov
            ]
            + [
                {
                    "nodeid": t,
                    "kind": "exempt_reason",
                    "action": f"{t} {NO_REASON}",
                    "because_of": [],
                    "elements": 0,
                }
                for t in sorted(passed)
                if t in self.exempt and not self.exempt[t].strip()
            ]
        )
        mode = _opt(cfg, "parametrize")
        merges = (
            []
            if mode == "off"
            else [
                {"members": members, "code": code}
                for members, code in parametrize_groups(
                    cfg.rootpath, [t for t, k in zip(m.tests, kept) if k]
                )
            ]
        )
        lists = {
            k: sorted(
                a["nodeid"] for a in actions if (a["kind"] == "slow") == (k == "slow")
            )
            for k in BASELINE_KEYS
        }
        fixed = sum(len(base[k] - set(lists[k])) for k in BASELINE_KEYS)
        if fixed:
            self.notes.append(
                f"{fixed} baseline entries are fixed; lock in with --strain-update-baseline"
            )
        update = cfg.getoption("--strain-update-baseline")
        if update:
            bp = _resolve(cfg, _opt(cfg, "baseline") or ".strain-baseline.json")
            bp.write_text(
                json.dumps({"version": __version__} | lists, indent=2) + "\n",
                encoding="utf-8",
            )
            self.notes.append(f"baseline written to {bp}")
            base = {k: set(v) for k, v in lists.items()}
        for a in actions:
            a["baseline"] = (
                a["nodeid"] in base["slow" if a["kind"] == "slow" else "accepted"]
            )
        violations = [a["nodeid"] for a in actions if not a["baseline"]]
        if mode == "fail" and not update:
            violations += ["parametrize: " + ", ".join(g["members"]) for g in merges]
        self.red = bool(violations)
        speed = self._speed(m, kept & ~slow)
        self.report = {
            "version": __version__,
            "mode": "branch" if m.branch else "line",
            "source": self.source,
            "metrics": {
                "tests": len(m.tests),
                "elements": m.elements,
                "merged_elements": int(m.a.shape[1]),
                "minimal_tests": int(kept.sum()),
                "minimal_runtime": float(m.cost[kept].sum()),
                "full_runtime": float(m.cost.sum()),
                "status": sol.status,
                "gap": sol.gap,
                "optimal": sol.optimal,
            },
            "gate": {"passed": not self.red, "violations": violations},
            "actions": actions,
            "parametrize": merges,
            "no_coverage": no_cov,
            "exempt": {t: self.exempt[t] for t in sorted(passed) if t in self.exempt},
            "slow": speed,
            "kept": [t for t, k in zip(m.tests, kept) if k],
        }
        self._render(m, passed, sol, actions, speed, merges if mode != "off" else [])
        rp = _opt(cfg, "report")
        if rp:
            out = _resolve(cfg, rp)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(self.report, indent=2), encoding="utf-8")
            self.notes.append(f"report: {out}")
        npz = _matrix_path(cfg)
        if npz is not None and not cfg.getoption("--strain-select"):
            cover.save(npz, m)
        if (
            self.red
            and not cfg.getoption("--strain-warn-only")
            and session.exitstatus == pytest.ExitCode.OK
        ):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def _actions(self, m, kept, slow, limit, passed) -> List[dict]:
        unit, one, root = m.unit, _one(m.unit), self.config.rootpath
        rows = []
        for t, (kind, why) in cover.explain(m, kept).items():
            nid, names = m.tests[t], [m.tests[k] for k, _ in why]
            n = int(m.weight[m.a.indices[m.a.indptr[t] : m.a.indptr[t + 1]]].sum())
            own = fingerprint_for(root, nid) if "[" not in nid else None
            dup = next(
                (y for y in names if own and own == fingerprint_for(root, y)), None
            )
            if kind == "same" and dup:
                kind, names, tail = "duplicate", [dup], f" (duplicate of {dup})"
            elif kind == "same":
                names, tail = names[:1], f": same {unit} as {names[0]}"
            elif kind == "subset":
                tail = f": every {one} it reaches is reached by {names[0]}"
            else:
                tail = f": its {_n(n, unit)} are all reached by " + ", ".join(
                    f"{y} ({k:,})" for y, (_, k) in zip(names, why)
                )
            reason = " (exceeds max time)" if slow[t] else ""
            rows.append(
                {
                    "nodeid": nid,
                    "kind": kind,
                    "action": f"delete {nid}{reason}{tail}",
                    "because_of": names,
                    "elements": n,
                }
            )
        groups: Dict[str, List[dict]] = defaultdict(list)
        for r in rows:
            if "[" in r["nodeid"]:
                groups[r["nodeid"].split("[", 1)[0]].append(r)
        cases_of = Counter(p.split("[", 1)[0] for p in passed if "[" in p)
        for fn, rs in groups.items():
            names = ", ".join(dict.fromkeys(y for r in rs for y in r["because_of"]))
            they = "they reach" if len(rs) > 1 else "it reaches"
            if len(rs) == cases_of[fn]:
                head = f"delete {fn} (all {len(rs)} cases)"
            else:
                cases = ", ".join("[" + r["nodeid"].split("[", 1)[1] for r in rs)
                head = f"drop case{'s' if len(rs) > 1 else ''} {cases} from the parametrize of {fn}"
            for r in rs:
                r["kind"], r["action"] = (
                    "case",
                    f"{head}: every {one} {they} is reached by {names}",
                )
        fast = np.asarray(m.a[~slow].sum(axis=0)).ravel() > 0
        for t in np.flatnonzero(kept & slow):
            nid, cap = m.tests[t], _s(limit)
            cols = m.a.indices[m.a.indptr[t] : m.a.indptr[t + 1]]
            where = "; ".join(cover.ranges(m, cols[~fast[cols]]))
            fix = (
                f"only slow tests reach {where} — write a test under {cap} that reaches "
                f"these, then delete {nid}"
                if where
                else "make it faster"
            )
            rows.append(
                {
                    "nodeid": nid,
                    "kind": "slow",
                    "action": f"too slow: {nid} takes {_s(m.cost[t])} > max {cap}; {fix}",
                    "because_of": [],
                    "elements": int(m.weight[cols[~fast[cols]]].sum()),
                }
            )
        return sorted(rows, key=lambda r: (r["kind"] != "slow", r["nodeid"]))

    def _speed(self, m: cover.Matrix, kept: np.ndarray) -> List[dict]:
        count = np.asarray(m.a[kept].sum(axis=0)).ravel()
        unique = cover.essential(m, kept)
        cand = np.flatnonzero(kept & ~m.exempt & (unique > 0))
        top = cand[np.argsort(-m.cost[cand], kind="stable")][
            : _opt(self.config, "show_slow")
        ]
        total = float(m.cost[kept].sum()) or 1.0
        out = []
        for t in top:
            cols = m.a.indices[m.a.indptr[t] : m.a.indptr[t + 1]]
            out.append(
                {
                    "nodeid": m.tests[t],
                    "duration": float(m.cost[t]),
                    "share": float(m.cost[t]) / total,
                    "unique": int(unique[t]),
                    "ranges": cover.ranges(m, cols[count[cols] == 1]),
                }
            )
        return out

    def _render(self, m, passed, sol, actions, speed, merges) -> None:
        unit, kept, out = m.unit, sol.selected, self.lines
        km, ks, fs = int(kept.sum()), _s(m.cost[kept].sum()), _s(m.cost.sum())
        ne = len(passed & set(self.exempt))
        out.append(
            (
                f"{len(passed):,} passed tests cover {_n(m.elements, unit)}; {km:,} of them "
                f"({ks} of {fs}) cover all of it"
                + (f" ({ne:,} exempt)" if ne else "")
                + "."
                + (" To make teastrainer green:" if self.red else ""),
                {},
            )
        )
        if not sol.optimal:
            out.append(
                (
                    f"solver: {sol.status}, gap {sol.gap:.2%}: not proven minimal; "
                    "raise --strain-time-limit",
                    {"yellow": True},
                )
            )
        todo = [a for a in actions if not a["baseline"]]
        lines = list(dict.fromkeys(a["action"] for a in todo))
        show = _opt(self.config, "show")
        out.extend((f"  {text}", {"red": True}) for text in lines[:show])
        if len(lines) > show:
            rp = _opt(self.config, "report")
            where = f"in {rp}" if rp else "(pass --strain-report FILE for all)"
            out.append((f"  ... {len(lines) - show} more {where}", {}))
        for g in merges:
            first, *rest = g["members"]
            names = ", ".join([first] + [r.rpartition("::")[2] for r in rest])
            out.append(
                (f"  parametrize: merge {names} into one test:", {"red": self.red})
            )
            out.extend((f"      {line}", {}) for line in g["code"].splitlines())
        accepted = len(actions) - len(todo)
        if any(a["kind"] not in ("slow", "exempt_reason") for a in todo):
            also = f" and the {accepted} baseline-accepted tests" if accepted else ""
            out.append(
                (
                    f"Removing these{also} leaves a suite with the same coverage, "
                    f"{_n(km, 'tests')}, {ks}, that teastrainer passes. {EXEMPT_HINT}",
                    {},
                )
            )
        if not self.red and accepted:
            out.append(
                (f"{accepted} flagged tests remain, all accepted in the baseline", {})
            )
        elif not self.red:
            free = len(m.tests) - ne
            out.append(
                (
                    f"every one of the {free:,} tests covers something no other test does"
                    + (f" ({ne} exempt)" if ne else ""),
                    {"green": True},
                )
            )
        if speed:
            out.append(
                (
                    "speed (advisory): slowest tests in the minimal suite; "
                    "a faster test reaching these makes it redundant",
                    {},
                )
            )
            out.extend(
                (
                    f"  {_s(s['duration'])} ({s['share']:.0%}) {s['nodeid']}: "
                    f"{_n(s['unique'], unit)} only it reaches: "
                    + "; ".join(s["ranges"]),
                    {},
                )
                for s in speed
            )

    def pytest_terminal_summary(self, terminalreporter) -> None:
        tr = terminalreporter
        if self.report is None:
            tr.write_sep("=", "pyteastrainer", yellow=True)
        else:
            warn = " (warn only)" if self.config.getoption("--strain-warn-only") else ""
            title = f"pyteastrainer: RED{warn}" if self.red else "pyteastrainer: GREEN"
            tr.write_sep("=", title, red=self.red, green=not self.red)
        for text, markup in self.lines:
            tr.write_line(text, **markup)
        for note in self.notes:
            tr.write_line(f"note: {note}")


class Selector:
    """Deselects tests outside the optimal suite of the last recorded matrix."""

    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        self.selection: Optional[tuple] = None

    def _select(self) -> tuple:
        if self.selection is None:
            path = _matrix_path(self.config)
            if path is None or not path.exists():
                self.selection = (
                    set(),
                    "pyteastrainer select: no recording; run --strain first",
                )
                return self.selection
            m = cover.load_npz(path)
            frac = _opt(self.config, "select_coverage")
            limit = _opt(self.config, "time_limit")
            sol = (
                cover.min_cover(m, _opt(self.config, "order").split(","), limit)
                if frac >= 1
                else cover.partial_cover(m, frac, limit)
            )
            s = cover.summary(m, sol.selected)
            self.selection = (
                {t for t, k in zip(m.tests, sol.selected) if not k},
                f"pyteastrainer select: running {s['tests']:,} of {len(m.tests):,} recorded "
                f"tests, {_s(s['runtime'])} of {_s(m.cost.sum())}, "
                f"{s['coverage']:.2%} of {m.unit}",
            )
        return self.selection

    def pytest_report_header(self) -> str:
        return self._select()[1]

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items) -> None:
        drop = self._select()[0]
        gone = [i for i in items if i.nodeid in drop]
        if gone:
            items[:] = [i for i in items if i.nodeid not in drop]
            config.hook.pytest_deselected(items=gone)


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "strain_exempt(reason): always keep this test in the minimal suite; it still "
        "counts toward coverage and can make other tests redundant.",
    )
    strain, select = config.getoption("--strain"), config.getoption("--strain-select")
    if not hasattr(config, "workerinput"):
        check_spaced_paths(config)
    record, merge = _opt(config, "record"), config.getoption("--strain-merge")
    if merge and not strain:
        raise pytest.UsageError("--strain-merge gates: add --strain")
    if (
        merge
        and getattr(config.option, "cov_source", None)
        and not getattr(config.option, "no_cov", False)
    ):
        raise pytest.UsageError(
            "--strain-merge reads combined coverage, which pytest-cov would erase: "
            "add --no-cov"
        )
    if merge and not merge_paths(config):
        raise pytest.UsageError(f"--strain-merge: no file matches {' '.join(merge)}")
    if merge:
        check_splits(
            {p: json.loads(p.read_text(encoding="utf-8")) for p in merge_paths(config)}
        )
    if strain and not merge and _split(config):
        raise pytest.UsageError(
            "pyteastrainer: pytest-split runs one group, and a group cannot be gated "
            "alone. Record each group with --strain-record FILE (no --strain), combine "
            "the coverage, then gate once with --strain --strain-merge 'FILES'; "
            "see docs/sharding.md"
        )
    if (strain and not merge) or record:
        recorder = Recorder(config)
        config.pluginmanager.register(recorder, "pyteastrainer_recorder")
    if not (strain or select or record):
        return
    if _opt(config, "order") not in {",".join(o) for o in cover.ORDERS}:
        raise pytest.UsageError("--strain-order must be count,time or time,count")
    if _opt(config, "parametrize") not in ("fail", "warn", "off"):
        raise pytest.UsageError("--strain-parametrize must be fail, warn or off")
    if not 0 < _opt(config, "select_coverage") <= 1:
        raise pytest.UsageError("--strain-select-coverage must be in (0, 1]")
    if select:
        config.pluginmanager.register(Selector(config), "pyteastrainer_select")
    if not (strain or record) or hasattr(config, "workerinput"):
        return
    distributed = getattr(config.option, "numprocesses", None) or (
        getattr(config.option, "dist", "no") != "no"
    )
    traced = getattr(config.option, "cov_source", None)
    if (distributed and not merge or record) and not traced:
        raise pytest.UsageError(
            "pyteastrainer: with -n or --strain-record, record coverage through "
            "pytest-cov: add --cov=SRC --cov-branch --cov-context=test"
        )
    gate = Gate(config)
    gate.recorder = config.pluginmanager.get_plugin("pyteastrainer_recorder")
    config.pluginmanager.register(gate, "pyteastrainer_gate")


def merge_paths(config: pytest.Config) -> List[Path]:
    """Record files named by ``--strain-merge`` globs, resolved against the rootdir."""
    found = {
        Path(p)
        for pattern in config.getoption("--strain-merge") or ()
        for p in glob.glob(str(_resolve(config, pattern)))
    }
    return sorted(found)
