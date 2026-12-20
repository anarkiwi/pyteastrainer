"""Plan bounded replay and render the evidence independently of gate decisions."""

from collections import defaultdict
from fnmatch import fnmatchcase
import html
import json
import math
from time import monotonic

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp

from . import review
from .options import _opt, _resolve


def enabled(config):
    return config.getoption("--strain-compute") or any(
        _opt(config, k) for k in ("report", "pysayme", "summary")
    )


def validate(config):
    if config.getoption("--strain-compute"):
        if not config.getoption("--strain") or _opt(config, "pysayme"):
            raise pytest.UsageError(
                "--strain-compute requires --strain and excludes --strain-pysayme"
            )
        budget = _opt(config, "compute_budget")
        if not math.isfinite(budget) or budget <= 0:
            raise pytest.UsageError(
                "--strain-compute-budget must be positive and finite"
            )


def relationships(report, costs):
    """Case witnesses, gate rivals, and the two costliest tests of each module."""
    edges = set()
    for key, rows in (("case_overlaps", "case_rows"), ("actions", "rows")):
        members = report.get(rows, {})
        representatives = {
            t: min(live, key=costs.__getitem__)
            for t, ids in members.items()
            if (live := [test for test in ids if test in costs])
        }
        for row in report.get(key, []):
            first = representatives.get(row["nodeid"], row["nodeid"])
            for rival in row["because_of"]:
                other = representatives.get(rival, rival)
                if first != other and first in costs and other in costs:
                    edges.add(tuple(sorted((first, other))))
    modules = defaultdict(list)
    for name in costs:
        modules[name.partition("::")[0]].append(name)
    for tests in modules.values():
        if len(tests) > 1:
            edges.add(tuple(sorted(sorted(tests, key=lambda t: (-costs[t], t))[:2])))
    return sorted(edges)


def select(edges, costs, budget, limit):
    """Maximise complete relationships under the estimated cost of two runs."""
    valid = [(a, b) for a, b in edges if 2 * (costs[a] + costs[b]) <= budget]
    tests = sorted({name for pair in valid for name in pair})
    prices = np.array([2 * costs[t] for t in tests])
    if prices.sum() <= budget:
        return tests, True
    indices = {name: i for i, name in enumerate(tests)}
    n, k = len(tests), len(valid)
    endpoints = np.array([[indices[a], indices[b]] for a, b in valid]).ravel()
    links = sparse.csr_matrix(
        (
            np.tile([-1.0, 1.0], 2 * k),
            (
                np.repeat(np.arange(2 * k), 2),
                np.column_stack((endpoints, n + np.repeat(np.arange(k), 2))).ravel(),
            ),
        ),
        shape=(2 * k, n + k),
    )
    price = np.r_[prices, np.zeros(k)]
    result = milp(
        price / (2 * budget) - np.r_[np.zeros(n), np.ones(k)],
        integrality=np.r_[np.ones(n), np.zeros(k)],
        bounds=Bounds(0, 1),
        constraints=[LinearConstraint(links, ub=0), LinearConstraint(price, ub=budget)],
        options={"time_limit": limit, "mip_rel_gap": 0.0},
    )
    if result.x is None:
        return [], False
    return [t for i, t in enumerate(tests) if result.x[i] > 0.5], result.success


def replay(config, report, costs):
    from pysayme.target import targeted_trace  # pylint: disable=import-outside-toplevel

    budget = _opt(config, "compute_budget")
    start = monotonic()
    patterns = config.getoption("--strain-compute-include")
    if patterns:
        costs = {
            t: d for t, d in costs.items() if any(fnmatchcase(t, p) for p in patterns)
        }
    edges = relationships(report, costs)
    selected, optimal = select(
        edges, costs, budget, min(budget, _opt(config, "time_limit"))
    )
    remaining = budget - (monotonic() - start)
    if selected and remaining > 0:
        data = targeted_trace(selected, config.rootpath, remaining)
    else:
        data = {
            "cross_tests": [],
            "complete": False,
            "diagnostics": ["No complete pair within budget"],
        }
    picked = set(selected)
    data.update(
        selected=selected,
        optimal=bool(optimal),
        budget=budget,
        relationships=len(edges),
        covered_pairs=sum(a in picked and b in picked for a, b in edges),
    )
    return data


def finish(config, report, evidence, costs, notes):
    matrix, checks, axes, params = evidence
    trace = _opt(config, "pysayme")
    data = {"cross_tests": []}
    if trace:
        try:
            data = json.loads(_resolve(config, trace).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise pytest.UsageError(f"invalid PySayMe report {trace}: {exc}") from exc
    elif config.getoption("--strain-compute"):
        data = replay(config, report, costs)
        report["replay"] = {k: v for k, v in data.items() if k != "cross_tests"}
        notes.extend(data["diagnostics"])
    groups, report["skipped_computations"] = review.computations(
        data, matrix, axes, checks, params
    )
    report["computations"] = groups
    index = defaultdict(list)
    for i, group in enumerate(groups):
        for name in group["consumers"]:
            index[name].append(i)
    for family in report["case_groups"]:
        names = [family["representative"], *family["cases"]]
        partitions = defaultdict(list)
        for name in names:
            partitions[tuple(index.get(name, ()))].append(name)
        family["computation_partitions"] = [
            {"groups": list(key), "members": ids}
            for key, ids in partitions.items()
            if key
        ]
    notes.append(
        f"advisory: {len(report['case_overlaps'])} overlapping cases in "
        f"{len(report['case_groups'])} groups, {len(groups)} shared computation groups"
    )
    summary = _opt(config, "summary")
    if summary:
        path = _resolve(config, summary)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown(report, _opt(config, "show")), encoding="utf-8")


def markdown(report, limit):
    """Bound the number of rows and escape test-controlled names."""

    def label(text):
        return (
            "<code>"
            + html.escape(text).replace("\n", " ").replace("|", "&#124;")
            + "</code>"
        )

    cases = report["case_groups"]
    groups = report["computations"]
    lines = [
        "## Pyteastrainer review",
        "",
        f"{len(report['case_overlaps'])} overlapping cases in {len(cases)} groups. "
        f"{len(groups)} matched computation groups.",
        "",
    ]
    if "replay" in report:
        run = report["replay"]
        lines.append(
            f"Replay selected {len(run['selected'])} tests for "
            f"{run['covered_pairs']} of {run['relationships']} pairs. "
            f"Completed: {run['complete']}."
        )
        lines.extend(label(d) for d in run["diagnostics"])
        resources = defaultdict(int)
        for row in run.get("discovery", []):
            if row.get("fingerprint") and len(row["consumers"]) > 1:
                resources[row["name"]] += 1
        lines.extend(
            f"- {label(op)} repeated across tests for {count} distinct input sets."
            for op, count in sorted(resources.items())
        )
    if groups:
        operations = defaultdict(list)
        for g in groups:
            operations[
                g.get("op", "unknown"),
                g["recommendation"],
                g.get("fixture_scope"),
                g["argument"],
            ].append(g)
        lines.extend(
            [
                "",
                "Operation | Groups | Review | Varying input | Fixture scope | Largest saving (ms)",
                "---|---:|---|---|---|---:",
            ]
        )
        for (op, action, scope, arg), matches in list(operations.items())[:limit]:
            lines.append(
                f"{label(op)} | {len(matches)} | {action} | {label(arg or '—')} | "
                f"{label(scope or '—')} | {1000*float(matches[0]['saving_s']):.3g}"
            )
    if cases:
        lines.extend(
            [
                "",
                "Coverage representative | Equal | Subset | Observed seconds",
                "---|---:|---:|---:",
            ]
        )
        for row in cases[:limit]:
            lines.append(
                f"{label(row['representative'])} | {row['equal']} | "
                f"{row['subset']} | {row['seconds']:.3f}"
            )
    lines.extend(
        [
            "",
            "Check assertions and input diversity before consolidation. "
            "Durations and estimated savings can overlap.",
            "",
        ]
    )
    return "\n".join(lines)
