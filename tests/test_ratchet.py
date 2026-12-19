import json

import numpy as np

from test_exempt import POS, TWIN
from test_plugin import OFF, _report

from pyteastrainer import __version__, mutate, plugin
from pyteastrainer.isolate import reseed

TEXT = (
    '@pytest.mark.strain_exempt(kind="source", reason="reads the text")\n'
    "def test_text():\n    assert True\n"
)
ARGS = ("--strain", "--strain-baseline", "b.json", "--strain-report", "r.json", *OFF)
NEW = (
    "exempt: test_mod.py::test_text is newly strain_exempt: remove the mark, or "
    "accept it with --strain-update-baseline"
)


def _baseline(pytester):
    return json.loads((pytester.path / "b.json").read_text())


def test_a_new_exemption_fails_until_the_baseline_records_it(project):
    pytester = project(POS)
    assert pytester.runpytest(*ARGS, "--strain-update-baseline").ret == 0
    assert _baseline(pytester)["exempt"] == []
    project(POS + TEXT)
    r = pytester.runpytest(*ARGS)
    assert r.ret == 1
    r.stdout.fnmatch_lines(["  " + NEW])
    report = _report(pytester)
    assert report["gate"]["violations"] == [NEW]
    assert report["exempt_new"] == ["test_mod.py::test_text"]
    assert pytester.runpytest(*ARGS, "--strain-update-baseline").ret == 0
    assert _baseline(pytester)["exempt"] == ["test_mod.py::test_text"]
    assert pytester.runpytest(*ARGS).ret == 0
    assert _report(pytester)["exempt_new"] == []


def test_an_exemption_that_is_gone_is_a_fixed_baseline_entry(project):
    pytester = project(POS + TEXT)
    assert pytester.runpytest(*ARGS, "--strain-update-baseline").ret == 0
    project(POS)
    r = pytester.runpytest(*ARGS)
    assert r.ret == 0
    r.stdout.fnmatch_lines(["note: 1 baseline entries are fixed*"])
    r = pytester.runpytest(*ARGS, "--strain-strict-baseline")
    assert r.ret == 1
    r.stdout.fnmatch_lines(
        ["  baseline: test_mod.py::test_text is fixed or no longer*"]
    )


def test_a_baseline_without_exemptions_does_not_ratchet_them(project):
    pytester = project(POS + TEXT)
    doc = {"version": __version__, "accepted": [], "slow": []}
    (pytester.path / "b.json").write_text(json.dumps(doc))
    assert pytester.runpytest(*ARGS).ret == 0
    assert _report(pytester)["exempt_new"] == []


def test_the_report_says_what_an_exemption_pushes_out_and_what_covers_it(project):
    mark = '@pytest.mark.strain_exempt(kind="value", reason="the label")\n'
    pytester = project(POS + mark + TWIN)
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    report = _report(pytester)
    assert report["exempt_pushes"] == {
        "test_mod.py::test_pos_too": ["test_mod.py::test_pos"]
    }
    assert report["exempt_covered_by"] == {
        "test_mod.py::test_pos_too": ["test_mod.py::test_pos"]
    }
    r.stdout.fnmatch_lines(
        [
            "1 strain_exempt test makes 1 test redundant by coverage (exempt_pushes in "
            "the report), most: test_mod.py::test_pos_too (1)"
        ]
    )


def test_an_exemption_that_pushes_nothing_out_has_no_line(project):
    pytester = project(POS + TEXT)
    r = pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    report = _report(pytester)
    assert report["exempt_pushes"] == {} and report["exempt_covered_by"] == {}
    assert "redundant by coverage" not in r.stdout.str()


DRAWS = """
import random
import numpy as np

def _draw(name):
    with open(name + ".txt", "a") as fh:
        fh.write(f"{random.random()} {np.random.rand()}\\n")

def test_a():
    _draw("a")
    assert classify(1) == "pos"

def test_b():
    _draw("b")
    assert classify(-1) == "neg"
"""


def test_a_seed_makes_a_test_draw_the_same_values_whatever_ran_before(project):
    pytester = project(DRAWS)
    assert pytester.runpytest("--strain", "--strain-seed", "7", *OFF).ret == 0
    assert (
        pytester.runpytest("--strain", "--strain-seed=7", "-k", "test_b", *OFF).ret == 0
    )
    pytester.makeini("[pytest]\npythonpath = .\nstrain_seed = 8\n")
    assert pytester.runpytest("--strain", "-k", "test_b", *OFF).ret == 0
    first, alone, other = (pytester.path / "b.txt").read_text().splitlines()
    assert first == alone != other
    assert (pytester.path / "a.txt").read_text().splitlines() != [first]


def test_reseed_seeds_from_the_seed_and_the_test_id():
    assert reseed(7, "t.py::a") == reseed(7, "t.py::a") != reseed(7, "t.py::b")
    drawn = np.random.rand()
    reseed(7, "t.py::b")
    assert np.random.rand() == drawn
    assert reseed(8, "t.py::b") != reseed(7, "t.py::b")


def test_the_plugin_is_measured_only_when_its_own_tracer_is_not_the_one_recording():
    assert plugin.looks_like_test_file(plugin.__file__)
    assert not plugin.looks_like_test_file(plugin.__file__, own=False)
    assert plugin.looks_like_test_file("/x/site-packages/pkg/mod.py", own=False)


EDGE = """
def test_mid():
    assert classify(3) == "pos" and classify(-3) == "neg"

@pytest.mark.strain_exempt(kind="value", reason="the labels next to zero")
def test_edge():
    assert classify(1) == "pos" and classify(-1) == "neg"
"""


def test_mutation_verifies_a_value_exemption_from_the_gates_own_report(project, capsys):
    pytester = project(EDGE)
    pytester.runpytest("--strain", "--strain-report", "r.json", *OFF)
    report = _report(pytester)
    assert report["exempt_covered_by"] == {
        "test_mod.py::test_edge": ["test_mod.py::test_mid"]
    }
    assert report["data"].endswith("coverage.sqlite")
    capsys.readouterr()
    args = [str(pytester.path / "r.json"), "--root", str(pytester.path)]
    assert mutate.main(args) == 0
    assert capsys.readouterr().out.splitlines() == [
        "earned: test_mod.py::test_edge fails and test_mod.py::test_mid passes with "
        "mod.py:4 '0 to 1'",
        "1 of 1 tests earn their place",
    ]
