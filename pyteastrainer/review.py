"""Advisory case coverage and cross-test computation evidence."""

from collections import defaultdict
from dataclasses import replace
import json
import os
import hashlib

import numpy as np
import pytest
from scipy import sparse
from tqdm import tqdm

from . import cover, fingerprint


def fold(matrix, rows, durations, exempt):
    """Union sparse case rows without decoding the coverage database twice."""
    if not rows:
        return matrix
    names, inverse = np.unique(
        [rows.get(t, t) for t in matrix.tests], return_inverse=True
    )
    names = names.tolist()
    group = sparse.csr_matrix(
        (np.ones(len(inverse), bool), (inverse, np.arange(len(inverse)))),
        shape=(len(names), len(inverse)),
    )
    a, _, columns = cover.merge_columns(group @ matrix.a)
    return replace(
        matrix,
        tests=names,
        a=a,
        column=columns[matrix.column],
        weight=np.bincount(columns, weights=matrix.weight),
        cost=np.array([durations[t] for t in names], float),
        exempt=np.array([t in exempt for t in names], bool),
    )


def case_overlaps(matrix, rows):
    """Compare distinct coverage signatures within each parametrized function."""
    groups = defaultdict(list)
    for i, test in enumerate(matrix.tests):
        if "[" in test:
            groups[test.partition("[")[0]].append(i)
    findings = []
    for indices in tqdm(groups.values(), desc="pyteastrainer cases", disable=None):
        if len(indices) < 2:
            continue
        block = matrix.a[indices]
        unique, _, inv = cover.merge_columns(block.T)
        first = np.full(unique.shape[1], len(indices))
        np.minimum.at(first, inv, np.arange(len(indices)))
        sizes = unique.getnnz(axis=0)
        overlaps = (unique.astype(float).T @ unique).tocsr()
        for pos, i in enumerate(indices):
            key = inv[pos]
            if first[key] != pos:
                kind, j = "same", first[key]
            else:
                row = overlaps[key]
                sup = row.indices[(row.data == sizes[key]) & (row.indices != key)]
                if not sup.size:
                    continue
                kind, j = "subset", first[sup[np.argmin(sizes[sup])]]
            name = matrix.tests[i]
            findings.append(
                {
                    "nodeid": name,
                    "kind": kind,
                    "because_of": [matrix.tests[indices[j]]],
                    "seconds": float(matrix.cost[i]),
                    "members": rows.get(name, [name]),
                }
            )
    return sorted(findings, key=lambda item: -item["seconds"])


def parameters(params):
    """Compare primitive parameter values without running user repr or publishing values."""
    return {
        key: (
            hashlib.blake2b(
                repr(value).encode("utf-8", "backslashreplace"), digest_size=16
            ).hexdigest()
            if type(value) in (int, float, bool, bytes, str, type(None))
            else None
        )
        for key, value in params.items()
    }


def differences(names, params):
    values = [params.get(t, {}) for t in names]
    return sorted(
        k
        for k in set().union(*values)
        if any(v.get(k) is None or v[k] != values[0].get(k) for v in values)
    )


def computations(path, matrix, rows, checks, params):
    """Join exact pytest node ids, retaining unmatched consumers as evidence."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))["cross_tests"]
        if not isinstance(data, list):
            raise ValueError("expected a list")
        index = {t: i for i, t in enumerate(matrix.tests)}
        result = []
        for group in data:
            names = sorted({rows.get(t, t) for t in group["scopes"]} & index.keys())
            if len(names) < 2:
                continue
            a = matrix.a[[index[t] for t in names]]
            counts = a.getnnz(axis=0)
            common = matrix.weight[counts == len(names)].sum()
            union = matrix.weight[counts > 0].sum()
            same = all(checks[t] and checks[t] == checks[names[0]] for t in names)
            varying = differences(group["scopes"], params)
            if group["argument"] is not None:
                action = "inspect_inputs"
            elif common == union and same and not varying:
                action = "verify_consolidation"
            else:
                action = "share_setup"
            result.append(
                dict(
                    group,
                    consumers=names,
                    differing_parameters=varying,
                    coverage_overlap=float(common / union),
                    same_assertion_source=same,
                    recommendation=action,
                )
            )
        return sorted(result, key=lambda g: -float(g["saving_s"]))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise pytest.UsageError(f"invalid PySayMe report {path}: {exc}") from exc


def advise(root, raw, axes, params, trace):
    members = defaultdict(list)
    durations = defaultdict(float)
    for t, d in zip(raw.tests, raw.cost):
        name = axes.get(t, t)
        members[name].append(t)
        durations[name] += d
    matrix = fold(raw, axes, durations, ())
    functions = {t.partition("[")[0] for t in matrix.tests}
    source = {t: fingerprint.assertions(root, t) for t in sorted(functions)}
    checks = {t: source[t.partition("[")[0]] for t in matrix.tests}
    findings = case_overlaps(matrix, members)
    for item in findings:
        item["differing_parameters"] = differences(
            item["members"] + members[item["because_of"][0]], params
        )
    return {
        "case_overlaps": findings,
        "case_rows": {k: v for k, v in members.items() if len(v) > 1},
        "assertions": source,
        "computations": (
            computations(trace, matrix, axes, checks, params) if trace else []
        ),
    }


def row_keys(items, cases: str, axes) -> dict[str, str]:
    """The row of every test that is not its own row. ``function`` folds a function's
    cases into one. Otherwise the cases of a function that differ only in the axes
    are one row, named by the ids they share."""
    if cases == "function":
        return {i.nodeid: i.nodeid.split("[", 1)[0] for i in items if "[" in i.nodeid}
    groups: dict[tuple, list[tuple]] = defaultdict(list)
    for item in items:
        spec = getattr(item, "callspec", None)
        ids = getattr(spec, "_idlist", None)
        if ids is None or not set(axes) & set(spec.params):
            continue
        rest = tuple(
            (n, id(v)) for n, v in sorted(spec.params.items()) if n not in axes
        )
        base = item.nodeid.split("[", 1)[0]
        groups[(base, len(ids), rest)].append((item.nodeid, ids))
    out = {}
    for (base, n, _), members in groups.items():
        shared = [
            members[0][1][k]
            for k in range(n)
            if len({ids[k] for _, ids in members}) == 1
        ]
        if len(members) > 1:
            key = base + ("[" + "-".join(shared) + "]" if shared else "")
            out.update({nodeid: key for nodeid, _ in members})
    return out


_SELF_DIR = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/") + "/"


def looks_like_test_file(path: str, own: bool = True) -> bool:
    """Whether ``path`` is test code or an installed package; ``own`` also counts this
    plugin, which the plugin's tracer would otherwise measure when it is under the rootdir.
    """
    p = path.replace("\\", "/")
    name = p.rsplit("/", 1)[-1]
    return (
        "/tests/" in p
        or "/test/" in p
        or name.startswith("test_")
        or name.endswith("_test.py")
        or name == "conftest.py"
        or "/site-packages/" in p
        or (own and p.startswith(_SELF_DIR))
    )
