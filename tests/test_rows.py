import json
import sys

import pytest

from test_plugin import COV, OFF, _report

from pyteastrainer.plugin import row_keys

CASES = """
@pytest.mark.parametrize("n", [-1, 0, 1, 2])
def test_each(n):
    assert classify(n) in ("neg", "zero", "pos")

def test_neg():
    assert classify(-1) == "neg"
"""

BACKEND = """
import pytest

@pytest.fixture(autouse=True, params=["native", "python"])
def backend(request):
    return request.param
"""

AXES = """
def test_pos():
    assert classify(3) == "pos"

@pytest.mark.parametrize("n,label", [(-1, "neg"), (0, "zero")])
def test_kind(n, label):
    assert classify(n) == label
"""


def test_function_rows_judge_a_parametrized_test_whole(project):
    pytester = project(CASES)
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    assert r.ret == 1
    by_case = _report(pytester)
    assert all("test_each[" in v for v in by_case["gate"]["violations"])
    first, second = ("test_mod.py::test_each[1]", "test_mod.py::test_each[2]")
    trace = {
        "cross_tests": [
            {"scopes": [first, second], "argument": None, "saving_s": 2},
            {"scopes": [first, second], "argument": "seed", "saving_s": 0},
            {"scopes": [first, "unknown"], "argument": None, "saving_s": 3},
            {
                "scopes": [first, "test_mod.py::test_neg"],
                "argument": None,
                "saving_s": 1,
            },
        ]
    }
    (pytester.path / "trace.json").write_text(json.dumps(trace), encoding="utf-8")
    r = pytester.runpytest(
        "--strain",
        "--strain-cases=function",
        "--strain-report=r.json",
        "--strain-pysayme=trace.json",
        *OFF,
    )
    assert r.ret == 1
    report = _report(pytester)
    assert report["kept"] == ["test_mod.py::test_each"]
    assert report["gate"]["violations"] == ["test_mod.py::test_neg"]
    assert report["metrics"]["tests"] == 2
    assert by_case["rows"] == {}
    assert report["rows"] == {
        "test_mod.py::test_each": [
            f"test_mod.py::test_each[{n}]" for n in (-1, 0, 1, 2)
        ]
    }
    (overlap,) = report["case_overlaps"]
    assert overlap["nodeid"] == second and overlap["because_of"] == [first]
    assert report["skipped_computations"] == {"folded": 0, "unmatched": 1}
    same, different, seed = report["computations"]
    assert same["recommendation"] == "share_setup"
    assert same["same_assertion_source"] and same["differing_parameters"] == ["n"]
    assert overlap["differing_parameters"] == ["n"]
    assert not different["same_assertion_source"] and different["coverage_overlap"] < 1
    assert different["recommendation"] == "share_setup"
    assert seed["recommendation"] == "inspect_inputs"

    r.stdout.fnmatch_lines(["2 passed tests cover * branches; 1 of them*"])


def test_function_rows_come_from_the_ini_and_survive_a_failed_case(project):
    pytester = project("""
@pytest.mark.parametrize("n", [-1, 0, 1])
def test_each(n):
    assert classify(n) in ("neg", "zero")
""")
    pytester.makeini("[pytest]\npythonpath = .\nstrain_cases = function\n")
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    r.assert_outcomes(passed=2, failed=1)
    report = _report(pytester)
    assert report["kept"] == ["test_mod.py::test_each"] and report["gate"]["passed"]
    assert report["metrics"]["tests"] == 1
    whole = report["metrics"]["elements"]
    r = pytester.runpytest(
        "--strain",
        "--strain-report",
        "r.json",
        *OFF,
        "--deselect",
        "test_mod.py::test_each[1]",
    )
    r.assert_outcomes(passed=2, deselected=1)
    assert _report(pytester)["metrics"]["elements"] == whole


@pytest.mark.parametrize("cov", [(), COV + ("-n", "2")], ids=["own", "xdist"])
def test_an_axis_folds_the_cases_coverage_cannot_tell_apart(project, monkeypatch, cov):
    monkeypatch.setenv("COVERAGE_CORE", "ctrace")
    pytester = project(AXES)
    pytester.makeconftest(BACKEND)
    args = ("--strain", "--strain-report", "r.json", *OFF, *cov)
    run = pytester.runpytest_subprocess if cov else pytester.runpytest
    r = run(*args)
    assert r.ret == 1
    assert len(_report(pytester)["gate"]["violations"]) == 3
    scopes = ["test_mod.py::test_pos[native]", "test_mod.py::test_pos[python]"]
    (pytester.path / "axis.json").write_text(
        json.dumps(
            {"cross_tests": [{"scopes": scopes, "argument": None, "saving_s": 1}]}
        ),
        encoding="utf-8",
    )
    r = run(*args, "--strain-axis", "backend", "--strain-pysayme=axis.json")
    assert r.ret == 0, r.stdout.str()
    report = _report(pytester)
    assert report["skipped_computations"] == {"folded": 1, "unmatched": 0}
    assert not report["computations"]
    assert report["kept"] == [
        "test_mod.py::test_kind[-1-neg]",
        "test_mod.py::test_kind[0-zero]",
        "test_mod.py::test_pos",
    ]
    r.assert_outcomes(passed=6)
    r.stdout.fnmatch_lines(["*pyteastrainer: GREEN*"])


def test_an_axis_a_test_does_not_take_leaves_its_name_alone(project):
    pytester = project(AXES)
    pytester.makeini("[pytest]\npythonpath = .\nstrain_axes = device\n")
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    assert r.ret == 0
    assert "test_mod.py::test_kind[-1-neg]" in _report(pytester)["kept"]


def _record(pytester, monkeypatch, group, *args):
    monkeypatch.setenv("COVERAGE_FILE", f".coverage.group-{group}")
    r = pytester.runpytest_subprocess(
        *COV, "--splits=2", f"--group={group}", f"--strain-record=g/{group}.json", *args
    )
    assert r.ret == 0, r.stdout.str()


def test_shards_carry_their_rows_into_the_merge(project, monkeypatch):
    monkeypatch.setenv("COVERAGE_CORE", "ctrace")
    pytester = project(CASES)
    for group in (1, 2):
        _record(pytester, monkeypatch, group, "--strain-cases=function")
    record = json.loads((pytester.path / "g" / "1.json").read_text())
    assert record["cases"] == "function" and record["axes"] == []
    assert set(record["rows"].values()) <= {"test_mod.py::test_each"}
    monkeypatch.delenv("COVERAGE_FILE")
    assert pytester.run(sys.executable, "-m", "coverage", "combine").ret == 0
    r = pytester.runpytest(
        "--strain",
        "--strain-merge=g/*.json",
        "--strain-report=r.json",
        *OFF,
        "--collect-only",
        "-q",
    )
    assert r.ret == 1
    report = _report(pytester)
    assert report["kept"] == ["test_mod.py::test_each"]
    assert report["gate"]["violations"] == ["test_mod.py::test_neg"]


def test_merge_refuses_records_with_different_rows(project, monkeypatch):
    monkeypatch.setenv("COVERAGE_CORE", "ctrace")
    pytester = project(CASES)
    _record(pytester, monkeypatch, 1, "--strain-cases=function")
    _record(pytester, monkeypatch, 2)
    r = pytester.runpytest_subprocess("--strain", "--strain-merge=g/*.json", "--no-cov")
    assert r.ret == pytest.ExitCode.USAGE_ERROR
    r.stderr.fnmatch_lines(
        ["*different strain_cases or strain_axes: case ??, function ??"]
    )


def test_merge_reads_a_record_written_before_kinds(project, monkeypatch):
    monkeypatch.setenv("COVERAGE_CORE", "ctrace")
    pytester = project(
        '@pytest.mark.strain_exempt(reason="reads source")\n'
        'def test_pos():\n    assert classify(3) == "pos"\n'
        'def test_neg():\n    assert classify(-1) == "neg"\n'
    )
    monkeypatch.setenv("COVERAGE_FILE", ".coverage")
    r = pytester.runpytest_subprocess(*COV, "--strain-record=g/1.json")
    assert r.ret == 0
    path = pytester.path / "g" / "1.json"
    old = json.loads(path.read_text())
    old = {k: v for k, v in old.items() if k not in ("rows", "cases", "axes")}
    old["exempt"] = {t: i["reason"] for t, i in old["exempt"].items()}
    path.write_text(json.dumps(old))
    r = pytester.runpytest(
        "--strain", "--strain-merge=g/*.json", "--strain-report=r.json", *OFF, "--co"
    )
    kinds = {a["kind"] for a in _report(pytester)["actions"]}
    assert r.ret == 1 and kinds == {"exempt_kind", "exempt_unneeded"}


def test_row_keys_name_a_row_by_the_ids_its_cases_share(pytester):
    pytester.makeconftest(BACKEND)
    items = pytester.getitems("""
import pytest

@pytest.mark.parametrize("n,label", [(-1, "neg"), (0, "zero")])
@pytest.mark.parametrize("device", ["cpu", "gpu"])
def test_kind(n, label, device):
    pass

def test_plain():
    pass
""")
    name = "test_row_keys_name_a_row_by_the_ids_its_cases_share.py::"
    assert len(items) == 10
    assert row_keys(items, "case", []) == {}
    assert row_keys(items, "case", ["nowhere"]) == {}
    whole = row_keys(items, "function", [])
    assert set(whole.values()) == {name + "test_kind", name + "test_plain"}
    one = row_keys(items, "case", ["backend"])
    assert one[name + "test_plain[python]"] == name + "test_plain"
    assert one[name + "test_kind[native-gpu-0-zero]"] == name + "test_kind[gpu-0-zero]"
    two = row_keys(items, "case", ["backend", "device"])
    assert sorted(set(two.values())) == [
        name + "test_kind[-1-neg]",
        name + "test_kind[0-zero]",
        name + "test_plain",
    ]
    assert row_keys(items[:1], "case", ["backend"]) == {}


def test_case_audit_folds_only_backend_and_reports_subset(project):
    pytester = project("""
@pytest.mark.parametrize("data", [[1], [2], [3], [4]], ids=list("abcd"))
def test_steps(data,request):
    n=data.pop()
    request.addfinalizer(lambda: data.append(n))
    assert classify(0) == "zero"
    if n>=3:
        assert classify(-1)=="neg"
    if n==4:
        assert classify(1)=="pos"
""")
    pytester.makeconftest(BACKEND)
    r = pytester.runpytest(
        "--strain",
        "--strain-cases=function",
        "--strain-axis=backend",
        "--strain-report=r.json",
        "--strain-summary=summary.md",
        *OFF,
    )
    assert r.ret == 0
    report = _report(pytester)
    (group,) = report["case_groups"]
    assert group["subset"] == 3 and group["equal"] == 0
    assert group["representative"] == "test_mod.py::test_steps[d]"
    assert group["differing_parameters"] == ["data"]
    assert len(report["case_rows"]) == 4
    for item in report["case_overlaps"]:
        assert item["because_of"] == [group["representative"]]
        assert len(item["members"]) == 2
        assert report["folded_parameters"][item["nodeid"]] == ["backend"]
    assert group["representative"] in (pytester.path / "summary.md").read_text()
