import json
import sys

import pytest

from test_plugin import OFF, _report

from pyteastrainer import __version__
from pyteastrainer.exempt import exemption
from pyteastrainer.isolate import import_all

POS = 'def test_pos():\n    assert classify(3) == "pos"\n\n'
TWIN = 'def test_pos_too():\n    assert classify(4) == "pos"\n'


def _findings(pytester, *args):
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF, *args)
    return r, {a["kind"]: a["action"] for a in _report(pytester)["actions"]}


@pytest.mark.parametrize(
    "mark,message",
    [
        (
            'reason="r"',
            "is marked strain_exempt with no kind: give kind= one of "
            "outside, source, differential, value",
        ),
        (
            'kind="vector", reason="r"',
            "is marked strain_exempt with unknown kind "
            "'vector': give kind= one of outside, source, differential, value",
        ),
        (
            'kind="outside", reason="r"',
            "is strain_exempt(kind='outside') without "
            "path=: name the unmeasured code it tests",
        ),
        (
            'kind="outside", reason="r", path="tool.sh"',
            "is strain_exempt(kind='outside') for tool.sh, which does not exist",
        ),
        (
            'kind="outside", reason="r", path=["run.sh", "mod.py"]',
            "is strain_exempt("
            "kind='outside') for mod.py, which coverage measures: remove the mark",
        ),
    ],
)
def test_an_exemption_names_a_kind_the_gate_can_check(project, mark, message):
    pytester = project(POS + f"@pytest.mark.strain_exempt({mark})\n" + TWIN)
    (pytester.path / "run.sh").write_text("true\n")
    r, found = _findings(pytester)
    assert r.ret == 1
    assert found["exempt_kind"] == f"test_mod.py::test_pos_too {message}"
    assert set(found) == {"exempt_kind", "same"}


@pytest.mark.parametrize(
    "mark",
    [
        'kind="outside", reason="tests the script", path="run.sh"',
        'kind="source", reason="reads the module text"',
        'kind="differential", reason="both classifiers agree"',
        'kind="value", reason="the label at the boundary"',
    ],
)
def test_a_typed_exemption_of_a_redundant_test_passes(project, mark):
    pytester = project(POS + f"@pytest.mark.strain_exempt({mark})\n" + TWIN)
    (pytester.path / "run.sh").write_text("true\n")
    r, found = _findings(pytester)
    assert r.ret == 1 and set(found) == {"same"}
    assert "test_mod.py::test_pos: same branches as test_mod.py::test_pos_too" in (
        found["same"]
    )
    assert "(test_mod.py::test_pos_too is kept by strain_exempt)" in found["same"]


def test_an_exemption_the_test_does_not_need_is_a_finding(project):
    pytester = project(
        POS
        + '@pytest.mark.strain_exempt(kind="value", reason="the label")\n'
        + 'def test_neg():\n    assert classify(-1) == "neg"\n'
    )
    r, found = _findings(pytester)
    assert r.ret == 1
    assert found == {
        "exempt_unneeded": "test_mod.py::test_neg is strain_exempt but reaches "
        "2 branches no other test does: remove the mark"
    }
    r = pytester.runpytest(
        "--strain", "--strain-baseline", "b.json", "--strain-update-baseline", *OFF
    )
    assert r.ret == 0
    assert json.loads((pytester.path / "b.json").read_text())["accepted"] == [
        "test_mod.py::test_neg"
    ]
    assert pytester.runpytest("--strain", "--strain-baseline", "b.json", *OFF).ret == 0


@pytest.mark.parametrize("kind,flagged", [("value", True), ("source", False)])
def test_a_value_exemption_has_to_assert(project, kind, flagged):
    pytester = project(
        POS
        + f'@pytest.mark.strain_exempt(kind="{kind}", reason="the label")\n'
        + "def test_pos_too():\n    classify(4)\n"
    )
    _, found = _findings(pytester)
    assert ("exempt_no_assert" in found) is flagged
    if flagged:
        assert found["exempt_no_assert"] == (
            "test_mod.py::test_pos_too is strain_exempt(kind='value') but makes no "
            "assertion: assert what it holds or remove the mark"
        )


@pytest.mark.parametrize("cap,ret", [(0, 1), (1, 0)])
def test_max_exempt_caps_the_exemptions(project, cap, ret):
    pytester = project(
        POS
        + '@pytest.mark.strain_exempt(kind="source", reason="reads the text")\n'
        + "def test_text():\n    assert True\n"
    )
    pytester.makeini(f"[pytest]\npythonpath = .\nstrain_max_exempt = {cap}\n")
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    assert r.ret == ret
    violations = _report(pytester)["gate"]["violations"]
    assert violations == (
        ["exempt: 1 tests are strain_exempt, over strain_max_exempt = 0"] if ret else []
    )
    if ret:
        r.stdout.fnmatch_lines(["  " + violations[0]])


SMOKE = """
def test_smoke():
    for n in (-1, 0, 1):
        classify(n)

def test_neg():
    assert classify(-1) == "neg"

def test_zero():
    assert classify(0) == "zero"

def test_pos():
    assert classify(1) == "pos"
"""


def test_the_cover_keeps_tests_that_assert_over_one_that_does_not(project):
    pytester = project(SMOKE)
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    assert r.ret == 1
    report = _report(pytester)
    assert report["gate"]["violations"] == ["test_mod.py::test_smoke"]
    assert report["kept"] == [
        "test_mod.py::test_neg",
        "test_mod.py::test_pos",
        "test_mod.py::test_zero",
    ]
    pytester.runpytest("--strain-select").assert_outcomes(passed=3, deselected=1)


def test_a_cover_that_asserts_nothing_is_said_to(project):
    pytester = project(
        "def test_smoke():\n    for n in (-1, 0, 1):\n        classify(n)\n\n" + POS
    )
    r = pytester.runpytest("--strain", *OFF)
    assert r.ret == 1
    r.stdout.fnmatch_lines(
        [
            "  redundant by coverage: test_mod.py::test_pos: every branch it reaches "
            "is reached by test_mod.py::test_smoke; fold what it asserts into "
            "test_mod.py::test_smoke, then delete it (test_mod.py::test_smoke asserts "
            "nothing of its own)"
        ]
    )


def _stale_baseline(project, version):
    pytester = project(POS + TWIN)
    doc = {
        "version": version,
        "accepted": ["test_mod.py::test_gone", "test_mod.py::test_pos"],
        "slow": [],
    }
    (pytester.path / "b.json").write_text(json.dumps(doc))
    return pytester


def test_a_strict_baseline_fails_on_entries_that_are_fixed(project):
    pytester = _stale_baseline(project, __version__)
    args = (
        "--strain",
        "--strain-baseline",
        "b.json",
        "--strain-report",
        "r.json",
        *OFF,
    )
    r = pytester.runpytest(*args)
    assert r.ret == 0
    assert "was written by" not in r.stdout.str()
    r.stdout.fnmatch_lines(["note: 1 baseline entries are fixed*"])
    r = pytester.runpytest(*args, "--strain-strict-baseline")
    assert r.ret == 1
    line = (
        "baseline: test_mod.py::test_gone is fixed or no longer exists; rerun with "
        "--strain-update-baseline"
    )
    r.stdout.fnmatch_lines(["  " + line])
    assert _report(pytester)["gate"]["violations"] == [line]
    pytester.makeini("[pytest]\npythonpath = .\nstrain_strict_baseline = true\n")
    assert pytester.runpytest(*args).ret == 1
    assert pytester.runpytest(*args, "--strain-update-baseline").ret == 0
    assert pytester.runpytest(*args).ret == 0


@pytest.mark.parametrize("version", ["0.3.1", ""])
def test_a_baseline_from_another_version_is_noted(project, version):
    pytester = _stale_baseline(project, version)
    r = pytester.runpytest("--strain", "--strain-baseline", "b.json", *OFF)
    r.stdout.fnmatch_lines(
        [
            f"note: baseline *b.json was written by pyteastrainer {version or 'unknown'}, "
            "this is *: regenerate it with --strain-update-baseline"
        ]
    )


def test_a_run_with_no_passed_test_is_not_green(project):
    pytester = project('def test_pos():\n    assert classify(3) == "neg"\n')
    r = pytester.runpytest("--strain")
    r.assert_outcomes(failed=1)
    assert "GREEN" not in r.stdout.str()
    r.stdout.fnmatch_lines(["note: no test passed, so nothing was gated"])


ISOLATED = {
    "pkg/__init__.py": "",
    "pkg/memo.py": (
        "import functools\n\n"
        "@functools.lru_cache(maxsize=None)\n"
        "def double(n):\n"
        "    if n < 0:\n"
        "        return 0\n"
        "    return 2 * n\n\n"
        "class Table:\n"
        "    @staticmethod\n"
        "    @functools.lru_cache(maxsize=None)\n"
        "    def triple(n):\n"
        "        if n < 0:\n"
        "            return 0\n"
        "        return 3 * n\n"
    ),
    "pkg/late.py": "def late(n):\n    if n:\n        return 1\n    return 0\n",
    "test_memo.py": (
        "from pkg.memo import Table, double\n\n"
        "def test_first():\n    assert double(2) == 4 and Table.triple(2) == 6\n\n"
        "def test_second():\n    assert double(2) == 4 and Table.triple(2) == 6\n\n"
        "def test_late():\n"
        "    from pkg.late import late\n"
        "    assert late(1) == 1\n"
    ),
}


def _isolated(pytester, ini=""):
    for name, text in ISOLATED.items():
        path = pytester.path / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(text)
    pytester.makeini("[pytest]\npythonpath = .\nstrain_source = pkg\n" + ini)
    return pytester


def test_isolate_clears_caches_so_a_cached_body_is_every_callers(pytester):
    _isolated(pytester)
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    assert r.ret == 1
    assert {a["kind"] for a in _report(pytester)["actions"]} == {"no_coverage"}
    _isolated(pytester, "strain_isolate = pkg\n")
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    assert r.ret == 1
    (action,) = _report(pytester)["actions"]
    assert action["kind"] == "duplicate"


def test_isolate_refuses_a_package_it_cannot_import_whole(pytester):
    _isolated(pytester, "strain_isolate =\n    pkg\n    nowhere\n")
    (pytester.path / "pkg" / "broken.py").write_text("import not_installed_here\n")
    r = pytester.runpytest("--strain")
    assert r.ret == pytest.ExitCode.USAGE_ERROR
    r.stderr.fnmatch_lines(
        [
            "*strain_isolate cannot import pkg.broken: ModuleNotFoundError: *"
            "not_installed_here*; nowhere: ModuleNotFoundError*"
        ]
    )


@pytest.mark.parametrize(
    "mark,info",
    [
        (pytest.mark.strain_exempt, {"reason": "", "kind": "", "path": []}),
        (
            pytest.mark.strain_exempt("why", kind="outside", path="run.sh"),
            {"reason": "why", "kind": "outside", "path": ["run.sh"]},
        ),
        (
            pytest.mark.strain_exempt(reason="why", kind="outside", path=("a", "b")),
            {"reason": "why", "kind": "outside", "path": ["a", "b"]},
        ),
    ],
)
def test_exemption_reads_the_mark(mark, info):
    assert exemption(mark.mark) == info


def test_import_all_imports_every_module_and_finds_their_caches(pytester, monkeypatch):
    _isolated(pytester)
    monkeypatch.syspath_prepend(str(pytester.path))
    caches = import_all(["pkg"])
    memo, late = sys.modules["pkg.memo"], sys.modules["pkg.late"]
    assert late.late(0) == 0
    assert {c.__wrapped__.__name__ for c in caches} == {"double", "triple"}
    assert memo.double(2) == 4 and memo.Table.triple(2) == 6
    for cache in caches:
        cache.cache_clear()
    assert memo.double.cache_info().currsize == 0
    assert memo.Table.triple.cache_info().currsize == 0
    (pytester.path / "pkg" / "broken.py").write_text("import not_installed_here\n")
    with pytest.raises(
        pytest.UsageError, match="cannot import pkg.broken: .*; nowhere"
    ):
        import_all(["pkg", "nowhere"])
