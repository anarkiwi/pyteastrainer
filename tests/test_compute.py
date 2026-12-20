import json

import numpy as np
import pytest

from pyteastrainer import compute, review


def test_plan_charges_a_shared_endpoint_once_and_respects_the_budget():
    costs = {"a": 2, "b": 3, "c": 1, "d": 1}
    edges = [("a", "b"), ("b", "c"), ("c", "d")]
    selected, optimal = compute.select(edges, costs, 12, 10)
    assert optimal and set(selected) == {"b", "c", "d"}
    assert compute.select(edges, costs, 3, 10) == ([], True)

    costs = {"a::f[1]": 1, "a::f[2]": 2, "a::other": 4, "b::peer": 2}
    report = {
        "rows": {"a::f": ["a::f[1]", "a::f[2]"]},
        "actions": [{"nodeid": "a::f", "because_of": ["b::peer"]}],
    }
    assert compute.relationships(report, costs) == [
        ("a::f[1]", "b::peer"),
        ("a::f[2]", "a::other"),
    ]


def test_unsupported_values_are_separate_from_known_array_differences():
    params = {
        str(n): review.parameters(
            {"a": np.array([n]), "same": [np.arange(3)], "opaque": object()}
        )
        for n in (0, 1)
    }
    assert review.differences(["0", "1"], params) == {
        "unknown_parameters": ["opaque"],
        "differing_parameters": ["a"],
    }


def test_replay_finds_common_helper_without_touching_gate_or_original_data(project):
    runner = project("""
from pathlib import Path

def build(value):
    assert Path(__file__).read_text()
    return classify(value)

@pytest.mark.parametrize("n",[1,2])
def test_table(n):
    assert build(1) == "pos"
    assert classify(n) == "pos"
""")
    result = runner.runpytest(
        "--strain",
        "--strain-compute",
        "--strain-compute-include=test_mod.py::*",
        "--strain-cases=function",
        "--strain-summary=summary.md",
    )
    assert result.ret == 0
    report = json.loads((runner.path / "strain-report.json").read_text())
    assert report["gate"]["passed"]
    assert report["replay"]["complete"], report["replay"]["diagnostics"]
    assert report["replay"]["covered_pairs"] == 1
    (group,) = [g for g in report["computations"] if g["op"].endswith(":build")]
    assert group["recommendation"] == "share_setup"
    assert group["fixture_scope"] == "module"
    text = (runner.path / "summary.md").read_text()
    assert "build" in text and "read_text" in text
    partitions = report["case_groups"][0]["computation_partitions"]
    assert len(partitions) == 1 and len(partitions[0]["members"]) == 2
    assert report["computations"][partitions[0]["groups"][0]]["op"].endswith(":build")


@pytest.mark.parametrize(
    "options",
    [
        (),
        ("--strain", "--strain-pysayme=groups.json"),
        ("--strain", "--strain-compute-budget=nan"),
    ],
)
def test_invalid_replay_options_fail_before_collection(project, options):
    runner = project("def test_should_not_run(): assert False")
    assert (
        runner.runpytest("--strain-compute", *options).ret
        == pytest.ExitCode.USAGE_ERROR
    )


def test_empty_selection_preserves_gate_and_explains_missing_trace(project):
    runner = project("def test_first(): assert classify(1)=='pos'")
    result = runner.runpytest(
        "--strain", "--strain-compute", "--strain-summary=summary.md"
    )
    assert result.ret == 0
    report = json.loads((runner.path / "strain-report.json").read_text())
    assert not report["replay"]["complete"] and report["replay"]["diagnostics"]
    assert "No complete pair" in (runner.path / "summary.md").read_text()
