"""pytest plugin: fail the run when tests add no coverage, and say which ones to remove.

Records per-test coverage (own tracer, or pytest-cov with ``--cov-context=test``), solves
the exact minimal covering suite with ``cover`` and gates on every test outside it.
"""

from __future__ import annotations

import functools
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import coverage
import numpy as np
import pytest

from . import __version__, compute, cover, options, review
from .review import looks_like_test_file, row_keys
from .exempt import CHECKED_KINDS, KINDS, NO_REASON, exemption
from .fingerprint import checks, clear_cache, fingerprint_for, parametrize_groups
from .isolate import import_all, reseed
from .options import (
    BASELINE_KEYS,
    _axes,
    _opt,
    _resolve,
    _split,
    check_spaced_paths,
    check_splits,
    merge_paths,
)

pytest_addoption = options.pytest_addoption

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
NO_COVERAGE = (
    "covers no measured source: add the code it tests to --strain-source / --cov, "
    "or delete it"
)
EXEMPT_HINT = (
    "Coverage cannot see what a test asserts: fold each input or assertion the named "
    "test lacks into it, as another row of a table it checks, before deleting "
    "anything. Cases that differ only in what coverage cannot tell apart are one row "
    "with strain_cases = function or strain_axes. strain_exempt(kind=..., reason=...) "
    "is for what is left (docs/adopting.md)."
)


def _s(seconds: float) -> str:
    return f"{seconds:,.2f} s"


def _one(unit: str) -> str:
    return unit[:-2] if unit.endswith("ches") else unit[:-1]


def _n(count: int, unit: str) -> str:
    return f"{count:,} {_one(unit) if count == 1 else unit}"


def _matrix_path(config: pytest.Config) -> Optional[Path]:
    cache = getattr(config, "cache", None)
    return None if cache is None else cache.mkdir("pyteastrainer") / "matrix.npz"


def _pytest_cov_of(config: pytest.Config) -> Optional[coverage.Coverage]:
    plug = config.pluginmanager.getplugin("_cov")
    return getattr(getattr(plug, "cov_controller", None), "cov", None)


class Recorder:
    """Runs where the tests run. Each shared (non-function) fixture instance records
    into its own ``cover.SHARED`` context, and every report names the instances its
    test uses, its row and its exemption, so the controller can credit a shared
    fixture's coverage to every test that uses it rather than to whichever test set it up.
    """

    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        self.own: Optional[coverage.Coverage] = None
        self.current = ""
        self.active: Dict[int, str] = {}
        self.rows: Dict[str, str] = {}
        self.axes: Dict[str, str] = {}
        self.caches: List[object] = []
        self.params: dict = {}
        self.seed: Optional[int] = _opt(config, "seed")

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items) -> None:
        self.axes = row_keys(items, "case", _axes(self.config))
        self.rows = (
            self.axes
            if _opt(self.config, "cases") == "case"
            else row_keys(items, "function", ())
        )

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection(self) -> None:
        self.caches = import_all(self.config.getini("strain_isolate"))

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
        for cache in self.caches:
            cache.cache_clear()
        if self.seed is not None:
            reseed(self.seed, item.nodeid)
        if hasattr(item, "callspec") and (
            _opt(self.config, "record") or compute.enabled(self.config)
        ):
            self.params = review.parameters(item.callspec.params)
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
        if item.nodeid in self.rows:
            report.strain_row = self.rows[item.nodeid]
        if report.when == "call" and hasattr(item, "callspec"):
            report.strain_params = self.params
        if item.nodeid in self.axes:
            report.strain_axis_row = self.axes[item.nodeid]
        mark = item.get_closest_marker("strain_exempt")
        if mark is not None:
            report.strain_exempt = exemption(mark)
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
        self.exempt: Dict[str, dict] = {}
        self.rows: Dict[str, str] = {}
        self.axes: Dict[str, str] = {}
        self.params: dict = {}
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
        info = getattr(report, "strain_exempt", None)
        if info is not None:
            self.exempt[nid] = dict(info)
        row = getattr(report, "strain_row", None)
        if row is not None:
            self.rows[nid] = row
        if hasattr(report, "strain_params"):
            self.params[nid] = report.strain_params
        if hasattr(report, "strain_axis_row"):
            self.axes[nid] = report.strain_axis_row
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
        update = self.config.getoption("--strain-update-baseline")
        if not path.exists():
            if not update:
                self.notes.append(
                    f"baseline {path} does not exist; "
                    "create it with --strain-update-baseline"
                )
            return None
        doc = json.loads(path.read_text(encoding="utf-8"))
        wrote = str(doc.get("version", ""))
        if not update and wrote.split(".")[:2] != __version__.split(".")[:2]:
            self.notes.append(
                f"baseline {path} was written by pyteastrainer {wrote or 'unknown'}, "
                f"this is {__version__}: regenerate it with --strain-update-baseline"
            )
        return {k: set(doc.get(k, [])) for k in BASELINE_KEYS} | {
            "exempt": set(doc["exempt"]) if "exempt" in doc else None
        }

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
            "rows": dict(sorted(self.rows.items())),
            "params": self.params,
            "axis_rows": dict(sorted(self.axes.items())),
            "cases": _opt(self.config, "cases"),
            "axes": _axes(self.config),
            "split": _split(self.config),
        }
        path.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
        self.notes.append(f"record: {path}")

    def _merge_records(self) -> None:
        paths = merge_paths(self.config)
        records = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
        self.passed, self.bad, self.exempt, self.rows = set(), set(), {}, {}
        self.durations, self.fixtures = defaultdict(float), defaultdict(set)
        self.axes = {}
        for doc in records:
            self.params.update(doc.get("params", {}))
            self.axes.update(doc.get("axis_rows", {}))
            self.passed.update(doc["passed"])
            self.bad.update(doc["bad"])
            self.rows.update(doc.get("rows", {}))
            for t, info in doc["exempt"].items():
                self.exempt[t] = (
                    {"reason": info, "kind": "", "path": []}
                    if isinstance(info, str)
                    else info
                )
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

    def _finding(self, nodeid: str, kind: str, text: str) -> dict:
        return {
            "nodeid": nodeid,
            "kind": kind,
            "action": f"{nodeid} {text}",
            "because_of": [],
            "because_of_exempt": [],
            "elements": 0,
        }

    def _exempt_findings(self, m: cover.Matrix, exempt: Dict[str, dict]) -> List[dict]:
        root = self.config.rootpath
        measured = {
            (root / f).resolve()
            for f in m.files
            if f and not looks_like_test_file(str(root / f), self.cov is not None)
        }
        unique = cover.essential(m)
        index = {t: i for i, t in enumerate(m.tests)}
        out = []
        for t, info in sorted(exempt.items()):
            kind = info["kind"]
            paths = {p: (root / p).resolve() for p in info["path"]}
            missing = [p for p, q in paths.items() if not q.exists()]
            inside = [p for p, q in paths.items() if q in measured]
            if not info["reason"].strip():
                out.append(self._finding(t, "exempt_reason", NO_REASON))
            if kind not in KINDS:
                what = f"unknown kind {kind!r}" if kind else "no kind"
                text = f"is marked strain_exempt with {what}: give kind= one of "
                out.append(self._finding(t, "exempt_kind", text + ", ".join(KINDS)))
            elif kind == "outside" and (not paths or missing or inside):
                text = (
                    "without path=: name the unmeasured code it tests"
                    if not paths
                    else (
                        f"for {', '.join(missing)}, which does not exist"
                        if missing
                        else f"for {', '.join(inside)}, which coverage measures: "
                        "remove the mark"
                    )
                )
                text = "is strain_exempt(kind='outside') " + text
                out.append(self._finding(t, "exempt_kind", text))
            if kind in CHECKED_KINDS and not checks(root, t):
                text = f"is strain_exempt(kind={kind!r}) but makes no assertion: "
                text += "assert what it holds or remove the mark"
                out.append(self._finding(t, "exempt_no_assert", text))
            if t in index and unique[index[t]] > 0:
                text = (
                    f"is strain_exempt but reaches {_n(int(unique[index[t]]), m.unit)} "
                )
                text += "no other test does: remove the mark"
                out.append(self._finding(t, "exempt_unneeded", text))
        return out

    def _gate(self, session: pytest.Session, path: Optional[Path]) -> None:
        cfg = self.config
        members = self.passed - self.bad
        passed = {self.rows.get(t, t) for t in members}
        if path is None or not path.exists():
            self.notes.append("no coverage data was recorded")
            return
        if not passed:
            self.notes.append("no test passed, so nothing was gated")
            return
        durations: Dict[str, float] = defaultdict(float)
        exempt: Dict[str, dict] = {}
        for t in sorted(members):
            durations[self.rows.get(t, t)] += self.durations[t]
            if t in self.exempt:
                exempt.setdefault(self.rows.get(t, t), self.exempt[t])
        detail = compute.enabled(cfg)
        advice = {}
        m = cover.load(
            str(path),
            tests=members,
            durations=self.durations if detail else durations,
            exempt=self.exempt if detail else exempt,
            keep_file=lambda p: not looks_like_test_file(p, self.cov is not None),
            root=str(cfg.rootpath) + os.sep,
            shared=self.fixtures,
            group=None if detail else self.rows,
        )
        if detail:
            matrix, checks_by_case, advice = review.advise(
                cfg.rootpath, m, self.axes, self.params
            )
            evidence = (matrix, checks_by_case, self.axes, self.params)
            m = review.fold(m, self.rows, durations, exempt)
        m.checks = np.array([checks(cfg.rootpath, t) for t in m.tests], np.int64)
        baseline = self._baseline()
        base = baseline or {k: set() for k in BASELINE_KEYS}
        known = base.get("exempt")
        new_exempt = [] if known is None else sorted(set(exempt) - known)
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
        no_cov = sorted(passed - set(m.tests) - set(exempt))
        actions = (
            self._actions(m, kept, slow, limit, passed)
            + [self._finding(t, "no_coverage", NO_COVERAGE) for t in no_cov]
            + self._exempt_findings(m, exempt)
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
                {a["nodeid"] for a in actions if (a["kind"] == "slow") == (k == "slow")}
            )
            for k in BASELINE_KEYS
        }
        lists["exempt"] = sorted(exempt)
        fixed = sorted(
            set().union(*(base[k] - set(lists[k]) for k in BASELINE_KEYS))
            | ((known or set()) - set(exempt))
        )
        if fixed:
            self.notes.append(
                f"{len(fixed)} baseline entries are fixed; lock in with --strain-update-baseline"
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
            new_exempt = []
        for a in actions:
            a["baseline"] = (
                a["nodeid"] in base["slow" if a["kind"] == "slow" else "accepted"]
            )
        violations = [a["nodeid"] for a in actions if not a["baseline"]]
        extra: List[str] = []
        cap = _opt(cfg, "max_exempt")
        if cap is not None and len(exempt) > cap:
            extra.append(
                f"exempt: {len(exempt):,} tests are strain_exempt, over "
                f"strain_max_exempt = {cap:,}"
            )
        extra += [
            f"exempt: {t} is newly strain_exempt: remove the mark, or accept it with "
            "--strain-update-baseline"
            for t in new_exempt
        ]
        if cfg.getoption("--strain-strict-baseline") or cfg.getini(
            "strain_strict_baseline"
        ):
            extra += [
                f"baseline: {t} is fixed or no longer exists; rerun with "
                "--strain-update-baseline"
                for t in fixed
            ]
        if not update:
            violations += extra
        if mode == "fail" and not update:
            violations += ["parametrize: " + ", ".join(g["members"]) for g in merges]
        self.red = bool(violations)
        speed = self._speed(m, kept & ~slow)
        pushes: Dict[str, List[str]] = defaultdict(list)
        for a in actions:
            for t in a["because_of_exempt"]:
                pushes[t].append(a["nodeid"])
        rivals = cover.explain(
            m,
            np.ones(len(m.tests), bool),
            np.flatnonzero(m.exempt & (cover.essential(m) == 0)),
        )
        folded: Dict[str, List[str]] = defaultdict(list)
        for t in sorted(members):
            if t in self.rows:
                folded[self.rows[t]].append(t)
        self.report = {
            **advice,
            "version": __version__,
            "mode": "branch" if m.branch else "line",
            "source": self.source,
            "data": str(path),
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
                "exempt": len(exempt),
                "exempt_share": len(exempt) / len(passed),
                "exempt_by_kind": dict(
                    sorted(
                        Counter(i["kind"] or "none" for i in exempt.values()).items()
                    )
                ),
            },
            "gate": {"passed": not self.red, "violations": violations},
            "actions": actions,
            "parametrize": merges,
            "no_coverage": no_cov,
            "exempt": {t: i["reason"] for t, i in sorted(exempt.items())},
            "exempt_kind": {t: i["kind"] for t, i in sorted(exempt.items())},
            "exempt_new": new_exempt,
            "exempt_pushes": dict(sorted(pushes.items())),
            "exempt_covered_by": {
                m.tests[t]: [
                    m.tests[k] for k, _ in (why[:1] if kind == "same" else why)
                ]
                for t, (kind, why) in sorted(rivals.items())
            },
            "rows": dict(folded),
            "slow": speed,
            "kept": [t for t, k in zip(m.tests, kept) if k],
        }
        if detail:
            compute.finish(
                cfg,
                self.report,
                evidence,
                {t: self.durations[t] for t in members},
                self.notes,
            )
        self._render(
            m,
            passed,
            sol,
            actions,
            speed,
            merges if mode != "off" else [],
            [] if update else extra,
        )
        rp = _opt(cfg, "report") or (
            "strain-report.json" if cfg.getoption("--strain-compute") else None
        )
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
        held = {t for t, e in zip(m.tests, m.exempt) if e}
        bare = {t for t, c in zip(m.tests, m.checks) if c == 0}

        def caveats(names):
            kept_by_mark = [y for y in names if y in held]
            text = "".join(f" ({y} is kept by strain_exempt)" for y in kept_by_mark)
            if names and all(y in bare for y in names):
                text += " (" + ", ".join(names) + " asserts nothing of its own)"
            return text, kept_by_mark

        rows = []
        for t, (kind, why) in cover.explain(m, kept).items():
            nid, names = m.tests[t], [m.tests[k] for k, _ in why]
            n = int(m.weight[m.a.indices[m.a.indptr[t] : m.a.indptr[t + 1]]].sum())
            own = fingerprint_for(root, nid) if "[" not in nid else None
            dup = next(
                (y for y in names if own and own == fingerprint_for(root, y)), None
            )
            fix = "fold what it asserts into those tests, then delete it"
            if kind == "same" and dup:
                kind, names, tail = "duplicate", [dup], f" (duplicate of {dup})"
                fix = "delete it"
            elif kind == "same":
                names, tail = names[:1], f": same {unit} as {names[0]}"
                fix = f"fold what it asserts into {names[0]}, then delete it"
            elif kind == "subset":
                tail = f": every {one} it reaches is reached by {names[0]}"
                fix = f"fold what it asserts into {names[0]}, then delete it"
            else:
                tail = f": its {_n(n, unit)} are all reached by " + ", ".join(
                    f"{y} ({k:,})" for y, (_, k) in zip(names, why)
                )
            reason = " (exceeds max time)" if slow[t] else ""
            note, marked = caveats(names)
            rows.append(
                {
                    "nodeid": nid,
                    "kind": kind,
                    "action": f"redundant by coverage: {nid}{reason}{tail}; {fix}{note}",
                    "because_of": names,
                    "because_of_exempt": marked,
                    "elements": n,
                }
            )
        groups: Dict[str, List[dict]] = defaultdict(list)
        for r in rows:
            if "[" in r["nodeid"]:
                groups[r["nodeid"].split("[", 1)[0]].append(r)
        cases_of = Counter(p.split("[", 1)[0] for p in passed if "[" in p)
        for fn, rs in groups.items():
            every = list(dict.fromkeys(y for r in rs for y in r["because_of"]))
            names = ", ".join(every)
            they = "they reach" if len(rs) > 1 else "it reaches"
            into = every[0] if len(every) == 1 else "those tests"
            if len(rs) == cases_of[fn]:
                head = f"redundant by coverage: {fn} (all {len(rs)} cases)"
                fix = f"; fold what it asserts into {into}, then delete it"
            else:
                cases = ", ".join("[" + r["nodeid"].split("[", 1)[1] for r in rs)
                head = f"drop case{'s' if len(rs) > 1 else ''} {cases} from the parametrize of {fn}"
                fix = ""
            for r in rs:
                r["kind"], r["action"] = (
                    "case",
                    f"{head}: every {one} {they} is reached by {names}{fix}"
                    + caveats(every)[0],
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
                    "because_of_exempt": [],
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

    def _render(self, m, passed, sol, actions, speed, merges, extra) -> None:
        unit, kept, out = m.unit, sol.selected, self.lines
        km, ks, fs = int(kept.sum()), _s(m.cost[kept].sum()), _s(m.cost.sum())
        ne = self.report["metrics"]["exempt"]
        out.append(
            (
                f"{len(passed):,} passed tests cover {_n(m.elements, unit)}; {km:,} of them "
                f"({ks} of {fs}) cover all of it"
                + (f" ({ne:,} exempt, {ne / len(passed):.0%})" if ne else "")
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
        lines = list(dict.fromkeys(a["action"] for a in todo)) + extra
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
        pushed = self.report["exempt_pushes"]
        if pushed:
            gone = len({t for names in pushed.values() for t in names})
            most = sorted(pushed, key=lambda t: (-len(pushed[t]), t))[:3]
            out.append(
                (
                    f"{_n(len(pushed), 'strain_exempt tests')} "
                    f"make{'s' if len(pushed) == 1 else ''} {_n(gone, 'tests')} "
                    "redundant by coverage (exempt_pushes in the report), most: "
                    + ", ".join(f"{t} ({len(pushed[t])})" for t in most),
                    {},
                )
            )
        accepted = len(actions) - len(todo)
        if any(not a["kind"].startswith(("slow", "exempt")) for a in todo):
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
            free = len(m.tests) - int(m.exempt.sum())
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
        "strain_exempt(kind, reason, path=None): keep this test in the minimal suite "
        "although other tests reach its branches. kind is one of: "
        + "; ".join(f"{k} ({v})" for k, v in KINDS.items())
        + ". It still counts toward coverage, so it can make other tests redundant.",
    )
    if os.environ.get("PYTEASTRAINER_CHILD") == "1":
        return
    compute.validate(config)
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
    if _opt(config, "cases") not in ("case", "function"):
        raise pytest.UsageError("--strain-cases must be case or function")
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
