import json

from pyteastrainer import survey

MARKED = """
import pytest

REASON = "reads the module text"
VALUE = pytest.mark.strain_exempt(kind="value", reason="the label")


@pytest.mark.strain_exempt(kind="source", reason=REASON)
def test_text():
    pass


@VALUE
def test_label():
    pass


@pytest.mark.strain_exempt("one case per rule")
@pytest.mark.parametrize("n", [1, pytest.param(2, marks=VALUE)])
def test_rules(n):
    pass


@pytest.mark.strain_exempt(kind="differential", reason="both engines agree")
class TestEngines:
    def test_a(self):
        pass

    def test_b(self):
        pass

    def helper(self):
        pass


def test_free():
    pass
"""

MODULE = """
import pytest

pytestmark = [pytest.mark.slow, pytest.mark.strain_exempt(kind="outside", reason="the script")]


def test_one():
    pass


def test_two():
    pass
"""


def _tree(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_marked.py").write_text(MARKED)
    (tests / "test_module.py").write_text(MODULE)
    (tests / "test_broken.py").write_text("def test_(:\n")
    (tests / "helper.py").write_text("def test_not_collected():\n    pass\n")
    skipped = tmp_path / ".venv" / "site-packages"
    skipped.mkdir(parents=True)
    (skipped / "test_vendor.py").write_text("def test_vendor():\n    pass\n")
    baseline = tmp_path / "b.json"
    accepted = ["tests/test_marked.py::test_free[a]", "tests/test_gone.py::test_x"]
    baseline.write_text(json.dumps({"accepted": accepted}))
    return baseline


def test_survey_counts_marks_by_scope_kind_and_reason(tmp_path):
    out = survey.survey(tmp_path, _tree(tmp_path))
    assert out["test_files"] == 3 and out["test_functions"] == 8
    assert out["unreadable"] == ["tests/test_broken.py"]
    assert (out["exempt"], out["accepted"], out["neither"]) == (7, 1, 0)
    assert out["stale_baseline"] == ["tests/test_gone.py::test_x"]
    assert out["by_kind"] == {
        "differential": 1,
        "none": 1,
        "outside": 1,
        "source": 1,
        "value": 2,
    }
    marks = {(m["scope"], m["name"]): m for m in out["marks"]}
    assert marks[("function", "test_text")]["reason"] == "reads the module text"
    assert marks[("function", "test_rules")]["reason"] == "one case per rule"
    assert marks[("class", "TestEngines")]["tests"] == [
        "tests/test_marked.py::TestEngines::test_a",
        "tests/test_marked.py::TestEngines::test_b",
    ]
    assert len(marks[("module", "tests/test_module.py")]["tests"]) == 2
    assert [m["kind"] for m in out["marks"] if m["scope"] == "param"] == ["value"]


def test_survey_cli_prints_the_shares_and_writes_the_marks(tmp_path, capsys):
    baseline = _tree(tmp_path)
    report = tmp_path / "s.json"
    args = [str(tmp_path), "--baseline", str(baseline), "--report", str(report)]
    assert survey.main(args) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "8 test functions in 3 files: 7 strain_exempt (88%), 1 accepted in the "
        "baseline (12%), 0 neither (0%)"
    )
    assert "  kind value: 2 marks" in lines
    assert "  1 baseline functions no longer exist" in lines
    assert "     2  the label" in lines
    assert len(json.loads(report.read_text())["marks"]) == 6
    assert survey.main([str(tmp_path)]) == 0
    assert "0 accepted in the baseline" in capsys.readouterr().out
