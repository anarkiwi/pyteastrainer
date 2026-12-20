import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest

from pyteastrainer import mutate

EDGE = "test_mod.py::test_edge"
MID = "test_mod.py::test_mid"
AGAIN = "test_mod.py::test_again"

TESTS = """
@pytest.mark.parametrize("n,want", [(1, "pos"), (-1, "neg")])
def test_edge(n, want):
    assert classify(n) == want

def test_mid():
    assert classify(3) == "pos"
    assert classify(-3) == "neg"

def test_again():
    assert classify(3) == "pos"
    assert classify(-3) == "neg"
"""

REPORT = {
    "exempt_kind": {EDGE: "value", AGAIN: "outside"},
    "exempt_covered_by": {EDGE: [MID], AGAIN: [MID]},
    "rows": {EDGE: [EDGE + "[1-pos]", EDGE + "[-1-neg]"]},
    "actions": [{"nodeid": AGAIN, "kind": "redundant", "because_of": [MID]}],
}

SMALL = """
def pick(a, b):
    if a < b and a is not None:
        return a + 1
    return not (b * 2.5 in (True, "x" + "y"))
"""


def _changes(source, lines):
    return [(m.line, m.change) for m in mutate.mutants(source, lines)]


def _write_report(path, report):
    path.write_text(json.dumps(report), encoding="utf-8")
    return str(path)


@pytest.fixture(name="recorded")
def _recorded(project, monkeypatch):
    """A project with per-test coverage contexts and a hand-written strain report."""
    pytester = project(TESTS)
    monkeypatch.setenv("COVERAGE_FILE", str(pytester.path / "c.db"))
    monkeypatch.setenv("COVERAGE_CORE", "ctrace")
    done = pytester.runpytest_subprocess(
        "-p",
        "no:pyteastrainer",
        "--cov=mod",
        "--cov-branch",
        "--cov-context=test",
        "--cov-report=",
    )
    done.assert_outcomes(passed=4)
    report = _write_report(pytester.path / "strain.json", REPORT)
    return pytester.path, report


def _main(root, report, *args):
    return mutate.main(
        [report, "--data", str(root / "c.db"), "--root", str(root), *args]
    )


def test_a_boundary_row_earns_its_place_over_a_midrange_rival(recorded, capsys):
    root, report = recorded
    source = (root / "mod.py").read_text(encoding="utf-8")
    out = root / "mutants.json"
    assert _main(root, report, "--report", str(out), "--", "-p", "no:randomly") == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed == [
        f"earned: {EDGE} fails and {MID} passes with mod.py:4 '0 to 1'",
        "1 of 1 tests earn their place",
    ]
    (result,) = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "earned"
    assert result["rivals"] == [MID]
    assert result["mutant"] == {
        "file": "mod.py",
        "line": 4,
        "col": 12,
        "change": "0 to 1",
    }
    assert (result["tried"], result["killed_by_subject"]) == (4, 2)
    assert result["killed_by_rivals_too"] == 1
    assert (root / "mod.py").read_text(encoding="utf-8") == source


def test_a_test_repeating_its_rivals_inputs_is_unearned(recorded, capsys):
    root, report = recorded
    assert _main(root, report, "--test", AGAIN, "--max-mutants", "3") == 1
    printed = capsys.readouterr().out.splitlines()
    assert printed == [
        f"unearned: {AGAIN} kills no mutant its rivals pass "
        f"(tried 3, killed 1, all killed by {MID} too): "
        "fold what it asserts into them or remove strain_exempt",
        "0 of 1 tests earn their place",
    ]


def test_comparisons_swap_only_their_first_operator():
    assert _changes("a < b <= c\n", {1}) == [(1, "< to <=")]
    swaps = {
        "<=": "<",
        ">": ">=",
        ">=": ">",
        "==": "!=",
        "!=": "==",
        "is": "is not",
        "is not": "is",
        "in": "not in",
        "not in": "in",
    }
    for old, new in swaps.items():
        source = f"a {old} b\n"
        (found,) = mutate.mutants(source, {1})
        assert found.change == f"{old} to {new}"
        assert mutate.mutate(source, found) == f"a {new} b\n"


def test_boolean_and_arithmetic_operators_swap_with_their_partner():
    for old, new in (("and", "or"), ("or", "and"), ("+", "-"), ("-", "+")):
        source = f"a {old} b\n"
        (found,) = mutate.mutants(source, {1})
        assert mutate.mutate(source, found) == f"a {new} b\n"
    for old, new in (("*", "/"), ("/", "*")):
        (found,) = mutate.mutants(f"a {old} b\n", {1})
        assert found.change == f"{old} to {new}"
    assert not mutate.mutants("a % b\n", {1})


def test_constants_flip_or_step_and_strings_are_left_alone():
    assert mutate.mutate("x = True\n", mutate.mutants("x = True\n", {1})[0]) == (
        "x = False\n"
    )
    assert mutate.mutate("x = 2.5\n", mutate.mutants("x = 2.5\n", {1})[0]) == (
        "x = 3.5\n"
    )
    assert _changes("x = 7\n", {1}) == [(1, "7 to 8")]
    assert not mutate.mutants('"""doc"""\nx = "a" + "b"\ny = f"{x}" + x\n', {1, 2, 3})
    assert not mutate.mutants("x = None\ny = 1j\n", {1, 2})


def test_a_negation_is_dropped_wherever_it_sits():
    source = "x = [not a, b]\nif not c:\n    pass\n"
    first, second = mutate.mutants(source, {1, 2})
    assert first.change == second.change == "not x to x"
    assert mutate.mutate(source, first).splitlines()[0] == "x = [a, b]"
    assert mutate.mutate(source, second).splitlines()[1] == "if c:"


def test_only_sites_on_the_reached_lines_are_mutated_in_position_order():
    assert _changes(SMALL, {3}) == [
        (3, "< to <="),
        (3, "and to or"),
        (3, "is not to is"),
    ]
    assert _changes(SMALL, {4, 5}) == [
        (4, "+ to -"),
        (4, "1 to 2"),
        (5, "not x to x"),
        (5, "* to /"),
        (5, "in to not in"),
        (5, "2.5 to 3.5"),
        (5, "True to False"),
    ]
    assert not mutate.mutants(SMALL, set())
    cols = [m.col for m in mutate.mutants(SMALL, {5})]
    assert cols == sorted(cols)


def test_a_mutant_changes_one_site_and_the_module_still_runs():
    scope = {}
    exec(SMALL, scope)  # pylint: disable=exec-used
    assert scope["pick"](1, 2) == 2
    site = next(m for m in mutate.mutants(SMALL, {4}) if m.change == "+ to -")
    changed = {}
    exec(mutate.mutate(SMALL, site), changed)  # pylint: disable=exec-used
    assert changed["pick"](1, 2) == 0
    assert changed["pick"](3, 2) is scope["pick"](3, 2) is True


def test_sampling_keeps_evenly_spaced_mutants_in_order():
    items = list(range(10))
    assert mutate.sample(items, 10) == items
    assert mutate.sample(items, 50) == items
    assert mutate.sample(items, 4) == [0, 3, 6, 9]
    assert mutate.sample(items, 1) == [0]
    assert mutate.sample(items, 0) == []


def test_lines_come_from_arcs_and_lines_under_the_root_outside_test_files(tmp_path):
    src = str(tmp_path / "pkg" / "a.py")
    elements = [
        (src, -1, 3),
        (src, 3, 5),
        (src, 5, -1),
        (str(tmp_path / "b.py"), 9),
        (str(tmp_path / "test_b.py"), 1),
        (str(tmp_path / "b_test.py"), 1),
        (str(tmp_path / "conftest.py"), 1),
        (str(tmp_path.parent / "elsewhere.py"), 1),
    ]
    assert mutate.lines_reached(elements, tmp_path) == {
        src: {3, 5},
        str(tmp_path / "b.py"): {9},
    }


def test_candidates_are_capped_across_files_and_skip_unreadable_ones(tmp_path):
    (tmp_path / "a.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("z = 3 < 4\n", encoding="utf-8")
    (tmp_path / "bad.py").write_text("def (:\n", encoding="utf-8")
    reached = {str(tmp_path / n): {1, 2} for n in ("b.py", "a.py", "bad.py", "gone.py")}
    found = mutate.candidates(reached, tmp_path, 50)
    assert [(c.rel, c.mutant.change) for c in found] == [
        ("a.py", "1 to 2"),
        ("a.py", "2 to 3"),
        ("b.py", "3 to 4"),
        ("b.py", "< to <="),
        ("b.py", "4 to 5"),
    ]
    capped = mutate.candidates(reached, tmp_path, 2)
    assert [mutate.describe(c) for c in capped] == [
        {"file": "a.py", "line": 1, "col": 4, "change": "1 to 2"},
        {"file": "b.py", "line": 1, "col": 8, "change": "4 to 5"},
    ]


def test_a_row_expands_to_its_members_and_a_node_id_to_itself():
    rows = {"t.py::test_a": ["t.py::test_a[1]", "t.py::test_a[2]"]}
    assert mutate.expand(["t.py::test_a", "t.py::test_b"], rows) == [
        "t.py::test_a[1]",
        "t.py::test_a[2]",
        "t.py::test_b",
    ]


def test_subjects_are_covered_exempt_tests_of_the_kinds_or_the_named_tests():
    report = {
        "exempt_kind": {
            "a": "value",
            "b": "outside",
            "c": "differential",
            "d": "value",
        },
        "exempt_covered_by": {"a": ["r"], "b": ["r"], "c": ["r", "s"], "d": []},
        "case_overlaps": [{"nodeid": "x[2]", "because_of": ["x[1]"]}],
        "actions": [{"nodeid": "f", "because_of": ["s"]}, {"nodeid": "g"}],
    }
    assert mutate.subjects(report, ["value", "differential"]) == [
        ("a", ["r"]),
        ("c", ["r", "s"]),
    ]
    assert mutate.subjects(report, ["outside"]) == [("b", ["r"])]
    assert mutate.subjects(report, ["value"], ["b", "f", "g", "nowhere"]) == [
        ("b", ["r"]),
        ("f", ["s"]),
        ("g", []),
        ("nowhere", []),
    ]
    assert mutate.subjects(report, [], ["x[2]"]) == [("x[2]", ["x[1]"])]
    assert not mutate.subjects({}, ["value"])


def _fake_run(failing):
    """A stand-in child pytest failing the tests named for a mutated source, and its calls."""
    calls = []

    def run(spec, nodeids):
        source = spec and spec["source"]
        calls.append((source, list(nodeids)))
        bad = set(nodeids) & set(failing.get(source, ()))
        return (1, "boom\n" * 40) if bad else (0, "")

    return run, calls


def _candidates(tmp_path, source="x = 1\ny = 2\nz = 3\n"):
    path = tmp_path / "m.py"
    path.write_text(source, encoding="utf-8")
    return mutate.candidates({str(path): {1, 2, 3}}, tmp_path, 50)


def test_verify_stops_at_the_first_mutant_only_the_subject_kills(tmp_path):
    found = _candidates(tmp_path)
    run, calls = _fake_run(
        {
            "x = 2\ny = 2\nz = 3\n": ["s1", "r"],
            "x = 1\ny = 3\nz = 3\n": ["s2"],
            "x = 1\ny = 2\nz = 4\n": ["s1"],
        }
    )
    result = mutate.verify("s", ["r"], {"s": ["s1", "s2"]}, found, run)
    assert result == {
        "test": "s",
        "rivals": ["r"],
        "status": "earned",
        "mutant": {"file": "m.py", "line": 2, "col": 4, "change": "2 to 3"},
        "tried": 2,
        "killed_by_subject": 2,
        "killed_by_rivals_too": 1,
    }
    assert calls[:2] == [(None, ["s1", "s2"]), (None, ["r"])]
    assert len(calls) == 6
    assert mutate.exit_status([result]) == 0


def test_verify_is_unearned_when_rivals_fail_every_mutant_the_subject_fails(tmp_path):
    found = _candidates(tmp_path)
    run, calls = _fake_run({"x = 2\ny = 2\nz = 3\n": ["s", "r2"]})
    result = mutate.verify("s", ["r1", "r2"], {}, found, run)
    assert result["status"] == "unearned" and result["mutant"] is None
    assert (result["tried"], result["killed_by_subject"]) == (3, 1)
    assert result["killed_by_rivals_too"] == 1
    assert len(calls) == 6
    assert "(tried 3, killed 1, all killed by r1, r2 too)" in mutate.line_for(result)
    assert mutate.exit_status([result]) == 1
    passing = mutate.verify("s", ["r1"], {}, found, _fake_run({})[0])
    assert "(tried 3, killed 0)" in mutate.line_for(passing)


def test_verify_reports_tests_that_fail_unmutated_as_broken(tmp_path):
    found = _candidates(tmp_path)
    for failing in ("s", "r"):
        run, calls = _fake_run({None: [failing]})
        result = mutate.verify("s", ["r"], {}, found, run)
        assert result["status"] == "broken"
        assert result["output"] == "\n".join(["boom"] * mutate.TAIL)
        assert all(source is None for source, _ in calls)
        line = mutate.line_for(result)
        assert line.startswith("broken: s or its rivals (r) do not pass unmutated\n")
        assert mutate.exit_status([result]) == 2


def test_verify_needs_rivals_and_mutation_sites(tmp_path):
    run, calls = _fake_run({})
    lonely = mutate.verify("s", [], {}, _candidates(tmp_path), run)
    assert lonely["status"] == "no_rivals" and not calls
    assert mutate.line_for(lonely).startswith("no rivals: s ")
    bare = mutate.verify("s", ["r"], {}, [], run)
    assert bare["status"] == "no_mutants"
    assert mutate.line_for(bare).startswith("no mutants: s ")
    assert mutate.exit_status([bare]) == 1
    assert mutate.exit_status([bare, lonely]) == 2


def test_several_rivals_are_named_together_in_the_earned_line(tmp_path):
    found = _candidates(tmp_path, "x = 1\n")
    result = mutate.verify(
        "s", ["r1", "r2"], {}, found, _fake_run({"x = 2\n": ["s"]})[0]
    )
    assert (
        mutate.line_for(result)
        == "earned: s fails and r1, r2 pass with m.py:1 '1 to 2'"
    )


def test_verify_all_mutates_what_every_member_of_a_row_reaches(tmp_path):
    path = tmp_path / "m.py"
    path.write_text("x = 1\ny = 2\nz = 3\n", encoding="utf-8")
    elements = {
        "s[a]": frozenset({(str(path), 1)}),
        "s[b]": frozenset({(str(path), -1, 3)}),
        "r": frozenset({(str(path), 2)}),
    }
    run, calls = _fake_run({})
    todo = [("s", ["r"]), ("unseen", ["r"])]
    rows = {"s": ["s[a]", "s[b]"]}
    results = mutate.verify_all(todo, rows, elements, tmp_path, 50, run)
    first, second = results[0], results[1]
    assert len(results) == 2
    assert (first["status"], first["tried"]) == ("unearned", 2)
    mutated = {source for source, _ in calls if source}
    assert mutated == {"x = 2\ny = 2\nz = 3\n", "x = 1\ny = 2\nz = 4\n"}
    assert second["status"] == "no_mutants"


def test_nothing_to_verify_is_a_pass(tmp_path, capsys):
    report = _write_report(tmp_path / "r.json", {"exempt_kind": {"a": "outside"}})
    assert mutate.main([report, "--kind", "value, source"]) == 0
    assert capsys.readouterr().out == (
        "no strain_exempt tests of kind value, source to verify\n"
    )


def test_a_named_test_without_rivals_is_an_error(tmp_path, capsys):
    report = _write_report(tmp_path / "r.json", {})
    out = tmp_path / "out.json"
    code = mutate.main(
        [
            report,
            "--test",
            "t.py::test_x",
            "--root",
            str(tmp_path),
            "--report",
            str(out),
        ]
    )
    assert code == 2
    printed = capsys.readouterr().out.splitlines()
    assert printed[0].startswith("no rivals: t.py::test_x ")
    assert printed[1] == "0 of 1 tests earn their place"
    assert json.loads(out.read_text(encoding="utf-8"))[0]["status"] == "no_rivals"


def test_a_missing_report_or_coverage_database_is_a_usage_error(tmp_path, capsys):
    assert mutate.main([str(tmp_path / "absent.json")]) == 2
    assert "cannot read report" in capsys.readouterr().err
    report = _write_report(
        tmp_path / "r.json",
        {"exempt_kind": {"a": "value"}, "exempt_covered_by": {"a": ["b"]}},
    )
    assert mutate.main([report, "--data", str(tmp_path / "absent.db")]) == 2
    assert "cannot read coverage data" in capsys.readouterr().err


def _tiny(tmp_path):
    (tmp_path / "tinymod.py").write_text(
        "def limit():\n    return 1\n", encoding="utf-8"
    )
    (tmp_path / "test_tiny.py").write_text(
        "import tinymod\n\n\ndef test_limit():\n    assert tinymod.limit() == 1\n",
        encoding="utf-8",
    )
    return {
        "file": str(tmp_path / "tinymod.py"),
        "source": "def limit():\n    return 2\n",
    }


def test_the_child_imports_the_mutant_and_leaves_the_file_and_caches_alone(tmp_path):
    spec = _tiny(tmp_path)
    on_disk = (tmp_path / "tinymod.py").read_text(encoding="utf-8")
    with_mutant = partial(mutate.run_child, tmp_path, str(tmp_path), 120, [])
    code, output = with_mutant(spec, ["test_tiny.py::test_limit"])
    assert code == 1 and "assert 2 == 1" in output
    assert (tmp_path / "tinymod.py").read_text(encoding="utf-8") == on_disk
    assert not list(tmp_path.rglob("tinymod*.pyc"))
    code, output = with_mutant(None, ["test_tiny.py::test_limit"])
    assert code == 0 and "1 passed" in output


def test_a_run_past_the_timeout_counts_as_a_failure(tmp_path):
    _tiny(tmp_path)
    (tmp_path / "test_slow.py").write_text(
        "import time\n\n\ndef test_slow():\n    time.sleep(60)\n", encoding="utf-8"
    )
    extra = ["-p", "no:pyteastrainer"]
    run = partial(mutate.run_child, tmp_path, str(tmp_path), 0.5, extra)
    code, output = run(None, ["test_slow.py::test_slow"])
    assert code != 0 and "timed out" in output


def test_the_finder_swaps_the_body_of_the_target_module_only(tmp_path, monkeypatch):
    spec = _tiny(tmp_path)
    (tmp_path / "tinyother.py").write_text("VALUE = 5\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = list(sys.meta_path)
    assert mutate.install(None) is None and sys.meta_path == before
    finder = mutate.install(spec)
    try:
        assert sys.meta_path[0] is finder
        assert finder.find_spec("tinyother") is None
        assert finder.find_spec("json") is None
        assert finder.find_spec("no_such_module_here") is None
        # pylint: disable-next=import-outside-toplevel,import-error
        import tinymod
        import tinyother  # pylint: disable=import-outside-toplevel,import-error

        assert tinymod.limit() == 2
        assert Path(tinymod.__file__) == tmp_path / "tinymod.py"
        assert tinyother.VALUE == 5
    finally:
        sys.meta_path.remove(finder)
        sys.modules.pop("tinymod", None)
        sys.modules.pop("tinyother", None)
    assert sys.meta_path == before


def test_child_mode_installs_the_spec_then_hands_its_arguments_to_pytest(
    tmp_path, monkeypatch
):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(_tiny(tmp_path)), encoding="utf-8")
    seen = []

    def fake_main(args):
        seen.append((list(args), sys.meta_path[0]))
        return pytest.ExitCode.TESTS_FAILED

    monkeypatch.setattr(mutate.pytest, "main", fake_main)
    before = list(sys.meta_path)
    try:
        assert mutate.main(["--child", str(spec_path), "-x", "t.py::test_a"]) == 1
        args, finder = seen.pop()
        assert args == ["-x", "t.py::test_a"]
        assert isinstance(finder, mutate.MutantFinder)
        assert finder.file == (tmp_path / "tinymod.py").resolve()
        spec_path.write_text("null", encoding="utf-8")
        assert mutate.child(str(spec_path), ["-q"]) == 1
        assert seen.pop()[1] is finder
    finally:
        sys.meta_path[:] = before


def test_the_module_runs_as_a_command(tmp_path):
    report = _write_report(tmp_path / "r.json", {})
    done = subprocess.run(
        [sys.executable, "-m", "pyteastrainer.mutate", report],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0
    assert "no strain_exempt tests of kind value, differential" in done.stdout
