import ast
import json

import numpy as np
import pytest
from coverage import CoverageData
from scipy import sparse

from pyteastrainer import cover
from pyteastrainer.fingerprint import (
    checks,
    fingerprint,
    parametrize_groups,
    suggest,
)


def _matrix(rows, cost=None, exempt=None):
    n, e = len(rows), 1 + max(max(r) for r in rows)
    a = sparse.lil_matrix((n, e), dtype=bool)
    for i, r in enumerate(rows):
        a[i, list(r)] = True
    merged, weight, column = cover.merge_columns(a.tocsr())
    return cover.Matrix(
        [f"t{i}" for i in range(n)],
        np.asarray(cost if cost is not None else np.ones(n), float),
        merged,
        weight,
        np.asarray(exempt if exempt is not None else np.zeros(n), bool),
        efile=np.zeros(e, np.int64),
        eline=np.arange(e) + 1,
        column=column,
        files=["mod.py"],
    )


def _kept(m, sol):
    return [t for t, s in zip(m.tests, sol.selected) if s]


DECOY = [{0, 1, 2}, {3, 4, 5}, {0, 1, 3, 4}]


def test_exact_cover_beats_greedy_on_a_decoy():
    m = _matrix(DECOY)
    assert cover.summary(m, cover.greedy(m))["tests"] == 3
    sol = cover.min_cover(m)
    assert _kept(m, sol) == ["t0", "t1"]
    assert sol.optimal and sol.gap == 0
    assert cover.summary(m, sol.selected)["coverage"] == 1.0


def test_greedy_takes_free_tests_first():
    m = _matrix([{0, 1, 2}, {0}, {1, 2}], cost=[1, 0, 0])
    assert cover.greedy(m).tolist() == [False, True, True]


def test_runtime_breaks_ties_between_equal_size_covers():
    m = _matrix([{0, 1}, {2, 3}, {0, 2}, {1, 3}], cost=[5, 5, 1, 1])
    assert _kept(m, cover.min_cover(m, ("count", "time"))) == ["t2", "t3"]


def test_time_first_trades_count_for_runtime():
    m = _matrix([{0, 1, 2, 3}, {0, 1}, {2, 3}], cost=[10, 1, 1])
    assert _kept(m, cover.min_cover(m, ("count", "time"))) == ["t0"]
    fast = cover.min_cover(m, ("time", "count")).selected
    assert cover.summary(m, fast) == {"tests": 2, "runtime": 2.0, "coverage": 1.0}


def test_exempt_is_forced_and_makes_its_twin_redundant():
    rows, cost = [{0, 1}, {0, 1}, {2}], [5, 1, 1]
    assert _kept(_matrix(rows, cost), cover.min_cover(_matrix(rows, cost))) == [
        "t1",
        "t2",
    ]
    m = _matrix(rows, cost, exempt=[True, False, False])
    assert _kept(m, cover.min_cover(m)) == ["t0", "t2"]


@pytest.mark.parametrize("accepted,dropped", [(0, "t0"), (1, "t1")])
def test_baseline_drops_the_accepted_test_even_when_it_is_faster(accepted, dropped):
    cost = np.full(3, 2.0)
    cost[accepted] = 1.0
    m = _matrix([{0, 1}, {0, 1}, {2}], cost=cost)
    baseline = np.arange(3) == accepted
    kept = _kept(m, cover.min_cover(m, baseline=baseline))
    assert dropped not in kept and len(kept) == 2


def test_slow_stage_replaces_a_slow_test_by_fast_ones():
    m = _matrix([{0, 1, 2}, {0}, {1, 2}], cost=[1, 1, 1])
    assert _kept(m, cover.min_cover(m)) == ["t0"]
    slow = np.array([True, False, False])
    assert _kept(m, cover.min_cover(m, slow=slow)) == ["t1", "t2"]


def test_slow_stage_keeps_a_slow_test_nothing_else_replaces():
    m = _matrix([{0, 1, 2}, {0}, {0, 1}], cost=[9, 1, 1])
    slow = np.array([True, False, False])
    kept = cover.min_cover(m, slow=slow).selected
    assert kept.tolist() == [True, False, False]
    fast = np.asarray(m.a[~slow].sum(axis=0)).ravel() > 0
    cols = m.a[0].indices
    assert cover.ranges(m, cols[~fast[cols]]) == ["mod.py:3"]


def test_all_essential_skips_the_solver(monkeypatch):
    def boom(*_, **__):
        raise AssertionError("solver called")

    monkeypatch.setattr(cover, "milp", boom)
    m = _matrix([{0, 1}, {1, 2}, {3}])
    sol = cover.min_cover(m, baseline=np.array([True, False, False]))
    assert sol.selected.all() and sol.status == "every test essential"
    with pytest.raises(AssertionError):
        cover.min_cover(_matrix([{0, 1}, {1}]))


def test_partial_cover_picks_the_cheap_subset():
    m = _matrix([{0, 1, 2, 3, 4}, {0, 1, 2, 3}, {4}], cost=[10, 1, 1])
    assert _kept(m, cover.partial_cover(m, 0.8)) == ["t1"]
    assert _kept(m, cover.partial_cover(m, 1.0)) == ["t1", "t2"]


def test_identical_columns_merge_with_their_weight():
    m = _matrix([{0, 1, 2}, {2}])
    assert m.a.shape[1] == 2
    assert sorted(m.weight.tolist()) == [1.0, 2.0]
    assert m.column[0] == m.column[1] != m.column[2]
    assert m.elements == 3


def test_essential_counts_weighted_unique_elements():
    m = _matrix([{0, 1, 2}, {2, 3}, {3}])
    assert cover.essential(m).tolist() == [2.0, 0.0, 0.0]
    assert cover.essential(m, np.array([True, False, True])).tolist() == [3.0, 0, 1]


def test_explain_classifies_same_subset_and_union():
    m = _matrix([{0, 1}, {2, 3}, {0, 1}, {0}, {1, 2}])
    why = cover.explain(m, np.array([True, True, False, False, False]))
    assert why[2] == ("same", [(0, 2)])
    assert why[3] == ("subset", [(0, 1)])
    assert why[4] == ("union", [(0, 1), (1, 1)])


def test_ranges_compacts_lines_per_file():
    m = _matrix([{0, 1, 2, 4}])
    m.files, m.efile = ["a.py", "b.py"], np.array([0, 0, 0, 0, 1])
    m.eline = np.array([3, 1, 2, 5, 7])
    assert cover.ranges(m, np.unique(m.column)) == ["a.py:1-3,5", "b.py:7"]


def test_npz_round_trip(tmp_path):
    m = _matrix(DECOY, cost=[1, 2, 3], exempt=[False, True, False])
    cover.save(tmp_path / "m.npz", m)
    back = cover.load_npz(tmp_path / "m.npz")
    assert back.tests == m.tests and back.branch
    assert (back.a != m.a).nnz == 0
    assert back.cost.tolist() == [1, 2, 3] and back.exempt.tolist() == [0, 1, 0]
    assert back.checks.tolist() == [1, 1, 1]
    m.checks = np.array([0, 2, 1])
    cover.save(tmp_path / "m.npz", m)
    assert cover.load_npz(tmp_path / "m.npz").checks.tolist() == [0, 2, 1]


def test_the_cover_drops_a_test_that_asserts_nothing_before_it_counts():
    m = _matrix([{0, 1, 2}, {0}, {1}, {2}], cost=[1, 5, 5, 5])
    assert _kept(m, cover.min_cover(m)) == ["t0"]
    m.checks = np.array([0, 1, 1, 1])
    assert _kept(m, cover.min_cover(m)) == ["t1", "t2", "t3"]
    m.checks = np.array([0, 0, 1, 1])
    assert _kept(m, cover.min_cover(m)) == ["t0"]


@pytest.mark.parametrize(
    "order,kept", [(("count", "time"), ["t1"]), (("time", "count"), ["t0"])]
)
def test_among_covers_of_one_size_the_cover_keeps_the_most_assertions(order, kept):
    m = _matrix([{0, 1}, {0, 1}, {0}], cost=[1, 2, 1])
    m.checks = np.array([1, 3, 9])
    assert _kept(m, cover.min_cover(m, order)) == kept


def test_explain_only_names_the_rivals_of_a_kept_test():
    m = _matrix([{0, 1}, {0}, {1}, {0, 1}, {2}])
    every = np.ones(5, bool)
    found = cover.explain(m, every, np.array([0, 1]))
    assert found[0] == ("same", [(3, 2)])
    assert found[1][0] == "subset" and found[1][1][0][0] in (0, 3)
    alone = cover.explain(m, np.array([1, 1, 1, 0, 0], bool), np.array([0]))
    assert alone == {0: ("union", [(1, 1), (2, 1)])}


@pytest.mark.parametrize("arcs", [True, False])
def test_load_folds_grouped_tests_into_one_row(tmp_path, arcs):
    m = cover.load(
        _db(tmp_path, arcs),
        tests=["t.py::a", "t.py::b", "t.py::consumer"],
        durations={"t.py::row": 3.0},
        exempt=["t.py::row"],
        keep_file=lambda p: not p.endswith("test_src.py"),
        root=str(tmp_path) + "/",
        shared={f"t.py::{t}": ["::fx"] for t in ("b", "consumer", "excluded", "gone")},
        group={
            "t.py::a": "t.py::row",
            "t.py::b": "t.py::row",
            "t.py::consumer": "t.py::only",
        },
    )
    assert m.tests == ["t.py::only", "t.py::row"] and m.cost.tolist() == [0.0, 3.0]
    assert m.exempt.tolist() == [False, True] and m.elements == 5
    assert cover.ranges(m, m.a.getrow(0).indices) == ["src.py:4"]
    assert cover.ranges(m, m.a.getrow(1).indices) == ["src.py:1-4,9"]


@pytest.mark.parametrize("arcs", [True, False])
def test_diff_lists_the_tests_two_recordings_disagree_on(tmp_path, arcs, capsys):
    first = _db(tmp_path, arcs)
    other = CoverageData(str(tmp_path / "d.db"))
    src = str(tmp_path / "src.py")
    for ctx, lines in [("t.py::a|run", [1, 2, 3, 9]), ("t.py::b|run", [9, 11])]:
        other.set_context(ctx)
        if arcs:
            other.add_arcs({src: [(-1, n) for n in lines]})
        else:
            other.add_lines({src: lines})
    other.write()
    out = cover.diff(first, str(tmp_path / "d.db"))
    assert out["tests"] == [4, 2] and out["same"] == 0
    assert set(out["differing"]) == {"t.py::a", "t.py::b"}
    assert len(out["differing"]["t.py::b"]) == 1
    assert out["only_first"] == ["strain-fixture:::fx", "t.py::gone"]
    assert out["only_second"] == []
    report = tmp_path / "diff.json"
    args = [first, "--diff", str(tmp_path / "d.db"), "--report", str(report)]
    assert cover.main(args) == 1
    assert json.loads(report.read_text()) == out
    text = capsys.readouterr().out
    assert (
        "0 tests reach the same elements in both recordings; 2 differ; 2 only" in text
    )
    assert f"  t.py::b: 1 elements differ in {src}" in text
    assert "  t.py::gone: in the first recording only" in text
    assert cover.main([first, "--diff", first]) == 0


def _db(tmp_path, arcs):
    data = CoverageData(str(tmp_path / "c.db"))
    src, tst = str(tmp_path / "src.py"), str(tmp_path / "test_src.py")
    for ctx, body in [
        ("t.py::a|setup", {src: [1, 2]}),
        ("t.py::a|run", {src: [2, 3, 9], tst: [1]}),
        ("t.py::b|run", {src: [9]}),
        ("t.py::gone|run", {src: [5]}),
        (cover.SHARED + "::fx", {src: [4]}),
        ("", {src: [7]}),
    ]:
        data.set_context(ctx)
        if arcs:
            data.add_arcs({f: [(-1, n) for n in ns] for f, ns in body.items()})
        else:
            data.add_lines(body)
    data.write()
    return str(tmp_path / "c.db")


@pytest.mark.parametrize(
    "arcs,shared,elements,where",
    [
        (False, None, 4, "src.py:1-3,9"),
        (True, None, 4, "src.py:1-3,9"),
        (True, {"t.py::b": ["::fx"], "t.py::gone": ["::fx"]}, 5, "src.py:1-4,9"),
    ],
)
def test_load_lines_and_arcs(tmp_path, arcs, shared, elements, where):
    m = cover.load(
        _db(tmp_path, arcs),
        tests=["t.py::a", "t.py::b"],
        durations={"t.py::a": 2.0},
        exempt=["t.py::b"],
        keep_file=lambda p: not p.endswith("test_src.py"),
        root=str(tmp_path) + "/",
        shared=shared,
    )
    assert m.branch is arcs and m.unit == ("branches" if arcs else "lines")
    assert m.tests == ["t.py::a", "t.py::b"]
    assert m.cost.tolist() == [2.0, 0.0] and m.exempt.tolist() == [False, True]
    assert m.elements == elements and m.a.shape[1] == 2 + bool(shared)
    assert cover.ranges(m, np.unique(m.column)) == [where]


def test_context_nodeid_strips_only_pytest_cov_phases():
    assert cover.context_nodeid("t.py::a[x|y]|run") == "t.py::a[x|y]"
    assert cover.context_nodeid("t.py::a[x|y]") == "t.py::a[x|y]"


def test_cli_on_recorded_contexts(project, monkeypatch, capsys):
    pytester = project(
        """
def test_neg():
    assert classify(-1) == "neg"

def test_zero():
    assert classify(0) == "zero"

def test_all():
    assert [classify(n) for n in (-1, 0, 1)] == ["neg", "zero", "pos"]

def test_broken():
    assert classify(1) == "neg"
""",
    )
    monkeypatch.setenv("COVERAGE_FILE", str(pytester.path / "c.db"))
    monkeypatch.setenv("COVERAGE_CORE", "ctrace")
    pytester.runpytest_subprocess(
        "-p",
        "no:pyteastrainer",
        "--cov=mod",
        "--cov-branch",
        "--cov-context=test",
        "--cov-report=",
        "--junitxml=j.xml",
    )
    capsys.readouterr()
    out = pytester.path / "r.json"
    args = [str(pytester.path / "c.db"), "--junit", str(pytester.path / "j.xml")]
    assert cover.main(args + ["--pareto", "0.5", "--report", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["matrix"]["excluded"] == ["test_mod.py::test_broken"]
    assert report["count,time"]["selected"] == ["test_mod.py::test_all"]
    assert report["count,time"]["coverage"] == 1.0
    assert report["pareto"][0]["coverage"] >= 0.5
    assert json.loads(capsys.readouterr().out)["matrix"]["excluded"] == 1


GROUP = '''
def test_a(tmp_path):
    """Doc."""
    result = classify(3, mode="x")
    assert result == "pos"

def test_b(tmp_path):
    assert classify(5, mode="y") == "pos"

def test_c(tmp_path):
    assert classify(-7, mode="z") == "pos"

def test_other_fixture(capsys):
    assert classify(9, mode="w") == "pos"

@pytest.mark.parametrize("n", [1])
def test_already(n):
    assert classify(n, mode="v") == "pos"

def test_d(tmp_path):
    assert classify(5, mode="y") == "neg"
'''


def test_suggest_parametrizes_the_differing_literals():
    fns = ast.parse(GROUP).body[:3]
    assert suggest(fns) == (
        "@pytest.mark.parametrize('p0, mode', [(3, 'x'), (5, 'y'), (-7, 'z')], "
        "ids=['test_a', 'test_b', 'test_c'])\n"
        "def test_a(tmp_path, p0, mode):\n"
        "    assert classify(p0, mode=mode) == 'pos'"
    )
    assert suggest([fns[1], fns[1]]) is None


def test_suggest_keeps_original_names_when_shapes_match():
    fns = ast.parse(
        "def t1():\n    r = f(1)\n    assert r\ndef t2():\n    q = f(2)\n    assert q\n"
    )
    assert suggest(fns.body).splitlines()[1:] == [
        "def t1(p0):",
        "    r = f(p0)",
        "    assert r",
    ]


def test_parametrize_groups_respect_arguments_and_existing_parametrize(tmp_path):
    (tmp_path / "test_g.py").write_text("import pytest\n" + GROUP)
    ids = [
        f"test_g.py::{n}"
        for n in ("test_a", "test_b", "test_other_fixture", "test_already[1]", "test_d")
    ]
    ((members, code),) = parametrize_groups(tmp_path, ids + ["test_g.py::missing"])
    assert members == ["test_g.py::test_a", "test_g.py::test_b", "test_g.py::test_d"]
    assert "ids=['test_a', 'test_b', 'test_d']" in code


def test_exact_fingerprint_ignores_local_names_and_temporaries():
    a, b, c = ast.parse(
        "def f():\n    x = g(1)\n    assert x\n"
        "def h():\n    assert g(1)\n"
        "def k():\n    assert other(1)\n"
    ).body
    assert fingerprint(a) == fingerprint(b) != fingerprint(c)


@pytest.mark.parametrize(
    "body,count",
    [
        ("assert f(1) == 2", 1),
        ("with pytest.raises(ValueError):\n        f(0)", 1),
        ("np.testing.assert_allclose(f(1), 2)", 1),
        ("mock.assert_called_once()", 1),
        ("check_frame(f(1))", 1),
        ("self.verifyEqual(f(1), 2)", 1),
        ("pytest.fail('no')", 1),
        ("assert f(1) == 2\n    assert f(2) == 3\n    check(f(3))", 3),
        ("f(1)", 0),
        ("x = f(1)\n    print(x)", 0),
    ],
)
def test_checks_counts_what_a_test_asserts(tmp_path, body, count):
    (tmp_path / "test_x.py").write_text(f"def test_it():\n    {body}\n")
    assert checks(tmp_path, "test_x.py::test_it[case]") == count
    assert checks(tmp_path, "test_x.py::test_missing") == 1
    assert checks(tmp_path, "nowhere.py::test_it") == 1


def test_shared_cost_is_paid_once_across_consumers():
    m = _matrix([{0, 1}, {0}, {1}], cost=[6, 1, 1])
    groups = [(3, ["t1", "t2"])]
    assert _kept(m, cover.shared_cover(m, groups)) == ["t1", "t2"]
    assert _kept(m, cover.shared_cover(m, groups + [(2, ["t2"])])) == ["t0"]
    m.exempt[1] = True
    assert _kept(m, cover.shared_cover(m, [(10, ["t1", "t2"])])) == ["t1", "t2"]
    with pytest.raises(ValueError, match="nonnegative"):
        cover.shared_cover(m, [(-1, ["t1"])])
