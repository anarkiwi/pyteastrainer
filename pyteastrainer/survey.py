"""Static survey of ``strain_exempt`` marks in a source tree, without running the suite.

Lists every mark with its scope, kind, reason and the test functions it covers, and
gives the share of test functions that are exempt, accepted in a baseline, or neither.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from tqdm import tqdm

FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
SKIP_DIRS = {"site-packages", ".venv", "venv", "node_modules", ".git"}


def _mark(node: ast.AST, aliases: Dict[str, ast.AST]) -> Optional[ast.AST]:
    """The ``strain_exempt`` expression ``node`` is, directly or through an alias."""
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Attribute) and target.attr == "strain_exempt":
        return node
    name = getattr(node, "id", getattr(node, "attr", None))
    return aliases.get(name)


def _text(mark: ast.AST, key: str, consts: Dict[str, str]) -> str:
    if not isinstance(mark, ast.Call):
        return ""
    value = next((k.value for k in mark.keywords if k.arg == key), None)
    if value is None and key == "reason" and mark.args:
        value = mark.args[0]
    if isinstance(value, ast.Constant):
        return " ".join(str(value.value).split())
    if isinstance(value, ast.Name) and value.id in consts:
        return " ".join(consts[value.id].split())
    return "" if value is None else ast.unparse(value)


def _tests(body: Sequence[ast.stmt], prefix: str = "") -> List[str]:
    out: List[str] = []
    for s in body:
        if isinstance(s, FUNCS) and s.name.startswith("test"):
            out.append(prefix + s.name)
        elif isinstance(s, ast.ClassDef) and s.name.startswith("Test"):
            out += _tests(s.body, f"{prefix}{s.name}::")
    return out


def _marks_in(expr: ast.AST, aliases: Dict[str, ast.AST]) -> List[ast.AST]:
    items = expr.elts if isinstance(expr, (ast.List, ast.Tuple)) else [expr]
    return [m for m in (_mark(i, aliases) for i in items) if m is not None]


def survey_file(path: Path, rel: str) -> dict:
    """Marks of one test file and the test functions it defines."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    consts: Dict[str, str] = {}
    aliases: Dict[str, ast.AST] = {}
    module_marks: List[ast.AST] = []
    for s in tree.body:
        if not (isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)):
            continue
        name = s.targets[0].id
        if name == "pytestmark":
            module_marks += _marks_in(s.value, aliases)
        elif isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
            consts[name] = s.value.value
        elif _mark(s.value, aliases) is not None:
            aliases[name] = _mark(s.value, aliases)
    tests = [f"{rel}::{t}" for t in _tests(tree.body)]
    marks = []

    def add(scope: str, name: str, mark: ast.AST, covered: List[str]) -> None:
        marks.append(
            {
                "file": rel,
                "line": mark.lineno,
                "scope": scope,
                "name": name,
                "kind": _text(mark, "kind", consts),
                "reason": _text(mark, "reason", consts),
                "tests": covered,
            }
        )

    for mark in module_marks:
        add("module", rel, mark, tests)

    def walk(body: Sequence[ast.stmt], prefix: str) -> None:
        for node in body:
            if not isinstance(node, FUNCS + (ast.ClassDef,)):
                continue
            is_class = isinstance(node, ast.ClassDef)
            inner = f"{prefix}{node.name}::"
            covered = (
                [f"{rel}::{t}" for t in _tests(node.body, inner)]
                if is_class
                else [f"{rel}::{prefix}{node.name}"]
            )
            for d in node.decorator_list:
                mark = _mark(d, aliases)
                if mark is not None:
                    add("class" if is_class else "function", node.name, mark, covered)
            if is_class:
                walk(node.body, inner)

    walk(tree.body, "")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "param":
            for k in node.keywords:
                for mark in _marks_in(k.value, aliases) if k.arg == "marks" else ():
                    add("param", ast.unparse(node)[:60], mark, [])
    return {"tests": tests, "marks": marks}


def survey(root: Path, baseline: Optional[Path] = None) -> dict:
    """Every mark under ``root`` and how much of the suite is outside the gate."""
    paths = sorted(
        p
        for p in root.rglob("*.py")
        if (p.name.startswith("test_") or p.name.endswith("_test.py"))
        and not SKIP_DIRS & set(p.relative_to(root).parts)
    )
    tests: List[str] = []
    marks: List[dict] = []
    unreadable: List[str] = []
    steps = tqdm(paths, desc="pyteastrainer survey", file=sys.stderr, disable=None)
    for p in steps:
        rel = p.relative_to(root).as_posix()
        try:
            found = survey_file(p, rel)
        except (SyntaxError, UnicodeDecodeError):
            unreadable.append(rel)
            continue
        tests += found["tests"]
        marks += found["marks"]
    exempt = {t for m in marks for t in m["tests"]}
    accepted_ids = (
        json.loads(baseline.read_text(encoding="utf-8")).get("accepted", [])
        if baseline
        else []
    )
    accepted = {t.split("[", 1)[0] for t in accepted_ids}
    known = set(tests)
    return {
        "test_files": len(paths),
        "test_functions": len(tests),
        "exempt": len(exempt),
        "accepted": len(accepted & known),
        "stale_baseline": sorted(accepted - known),
        "neither": len(known - exempt - accepted),
        "by_kind": dict(sorted(Counter(m["kind"] or "none" for m in marks).items())),
        "unreadable": unreadable,
        "marks": marks,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("root", help="directory holding the test files")
    p.add_argument("--baseline", help="strain baseline file to count accepted tests")
    p.add_argument("--report", help="write every mark here as JSON")
    args = p.parse_args(argv)
    out = survey(Path(args.root), Path(args.baseline) if args.baseline else None)
    if args.report:
        Path(args.report).write_text(json.dumps(out, indent=1), encoding="utf-8")
    n = max(out["test_functions"], 1)
    print(
        f"{out['test_functions']:,} test functions in {out['test_files']:,} files: "
        f"{out['exempt']:,} strain_exempt ({out['exempt'] / n:.0%}), "
        f"{out['accepted']:,} accepted in the baseline ({out['accepted'] / n:.0%}), "
        f"{out['neither']:,} neither ({out['neither'] / n:.0%})"
    )
    for kind, count in out["by_kind"].items():
        print(f"  kind {kind}: {count:,} marks")
    if out["stale_baseline"]:
        print(f"  {len(out['stale_baseline']):,} baseline functions no longer exist")
    reasons = Counter(m["reason"] for m in out["marks"])
    for reason, count in reasons.most_common():
        print(f"  {count:4d}  {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
