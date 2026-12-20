"""Check that a test covered by others earns its place by killing a mutant they pass.

Mutates the source lines a test reaches, one small change at a time, without touching
the files on disk. The test earns its place when it fails on a change that the tests
named as covering it still pass.
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import tempfile
from functools import partial
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pytest
from tqdm import tqdm

COMPARE = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
    ast.In: ast.NotIn,
    ast.NotIn: ast.In,
}
BOOL = {ast.And: ast.Or, ast.Or: ast.And}
BINARY = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}
SYMBOL = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Is: "is",
    ast.IsNot: "is not",
    ast.In: "in",
    ast.NotIn: "not in",
    ast.And: "and",
    ast.Or: "or",
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
}
PYTEST_ARGS = ("-x", "-q", "-p", "no:cacheprovider")
FAILED = ("broken", "no_rivals")
TAIL = 15

Run = Callable[[Optional[dict], Sequence[str]], Tuple[int, str]]


class Mutant(NamedTuple):
    """One mutation site: where it is, what changes, and the node's ``ast.walk`` position."""

    line: int
    col: int
    change: str
    index: int


class Candidate(NamedTuple):
    """A mutant of one file under the root."""

    path: str
    rel: str
    source: str
    mutant: Mutant


def is_test_file(path: Path) -> bool:
    name = path.name
    return (
        name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
    )


def lines_reached(elements: Iterable[tuple], root: Path) -> Dict[str, set]:
    """Lines per source file under ``root`` from arc or line elements, test files left out."""
    root = root.resolve()
    out: Dict[str, set] = {}
    for path, *numbers in elements:
        resolved = Path(path).resolve()
        if not resolved.is_relative_to(root) or is_test_file(resolved):
            continue
        out.setdefault(str(resolved), set()).update(n for n in numbers if n > 0)
    return out


def _is_text(node: ast.AST) -> bool:
    return isinstance(node, ast.JoinedStr) or (
        isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))
    )


def _swap(op: ast.AST, table: dict) -> Optional[str]:
    return (
        f"{SYMBOL[type(op)]} to {SYMBOL[table[type(op)]]}"
        if type(op) in table
        else None
    )


def _constant(value: object) -> Optional[str]:
    if isinstance(value, bool):
        return f"{value} to {not value}"
    if isinstance(value, (int, float)):
        return f"{value!r} to {value + 1!r}"
    return None


def _change(node: ast.AST) -> Optional[str]:
    """The mutation ``node`` offers, as ``old to new``."""
    change = None
    if isinstance(node, ast.Compare):
        change = _swap(node.ops[0], COMPARE)
    elif isinstance(node, ast.BoolOp):
        change = _swap(node.op, BOOL)
    elif isinstance(node, ast.BinOp):
        if not (_is_text(node.left) or _is_text(node.right)):
            change = _swap(node.op, BINARY)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        change = "not x to x"
    elif isinstance(node, ast.Constant):
        change = _constant(node.value)
    return change


def mutants(source: str, lines: Iterable[int]) -> List[Mutant]:
    """Every mutation site of ``source`` on one of ``lines``, ordered by position."""
    wanted = set(lines)
    found = []
    for index, node in enumerate(ast.walk(ast.parse(source))):
        if getattr(node, "lineno", None) not in wanted:
            continue
        change = _change(node)
        if change is not None:
            found.append(Mutant(node.lineno, node.col_offset, change, index))
    return sorted(found)


def _replace(tree: ast.AST, old: ast.AST, new: ast.AST) -> None:
    for parent in ast.walk(tree):
        for name, value in ast.iter_fields(parent):
            if value is old:
                setattr(parent, name, new)
            elif isinstance(value, list):
                value[:] = [new if v is old else v for v in value]


def mutate(source: str, mutant: Mutant) -> str:
    """The module text of ``source`` with ``mutant`` applied."""
    tree = ast.parse(source)
    node = list(ast.walk(tree))[mutant.index]
    if isinstance(node, ast.Compare):
        node.ops[0] = COMPARE[type(node.ops[0])]()
    elif isinstance(node, ast.BoolOp):
        node.op = BOOL[type(node.op)]()
    elif isinstance(node, ast.BinOp):
        node.op = BINARY[type(node.op)]()
    elif isinstance(node, ast.UnaryOp):
        _replace(tree, node, node.operand)
    elif isinstance(node.value, bool):
        node.value = not node.value
    else:
        node.value = node.value + 1
    return ast.unparse(tree) + "\n"


def sample(items: Sequence, limit: int) -> list:
    """At most ``limit`` evenly spaced members of ``items``, in order."""
    if len(items) <= limit:
        return list(items)
    picks = np.unique(np.linspace(0, len(items) - 1, max(limit, 0)).round().astype(int))
    return [items[i] for i in picks.tolist()]


def candidates(reached: Dict[str, set], root: Path, limit: int) -> List[Candidate]:
    """A capped, ordered sample of the mutants of every readable file in ``reached``."""
    root = root.resolve()
    found: List[Candidate] = []
    for path in sorted(reached):
        try:
            source = Path(path).read_text(encoding="utf-8")
            sites = mutants(source, reached[path])
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        rel = Path(path).relative_to(root).as_posix()
        found += [Candidate(path, rel, source, m) for m in sites]
    return sample(found, limit)


def expand(names: Iterable[str], rows: Dict[str, List[str]]) -> List[str]:
    """Pytest node ids of ``names``, a row standing for its members."""
    return [nodeid for name in names for nodeid in rows.get(name, [name])]


def subjects(
    report: dict, kinds: Iterable[str], named: Sequence[str] = ()
) -> List[Tuple[str, List[str]]]:
    """Each test to verify and its rivals: ``named``, else covered exempt tests of ``kinds``."""
    covered = report.get("exempt_covered_by") or {}
    if named:
        flagged = {
            a.get("nodeid"): list(a.get("because_of") or [])
            for a in [*report.get("case_overlaps", []), *report.get("actions", [])]
        }
        return [(t, list(covered.get(t) or flagged.get(t) or [])) for t in named]
    wanted = set(kinds)
    kind_of = report.get("exempt_kind") or {}
    return [
        (t, list(rivals))
        for t, rivals in covered.items()
        if rivals and kind_of.get(t) in wanted
    ]


def describe(candidate: Candidate) -> dict:
    m = candidate.mutant
    return {"file": candidate.rel, "line": m.line, "col": m.col, "change": m.change}


def _result(test: str, rivals: List[str], status: str, **extra) -> dict:
    out = {
        "test": test,
        "rivals": rivals,
        "status": status,
        "mutant": None,
        "tried": 0,
        "killed_by_subject": 0,
        "killed_by_rivals_too": 0,
    }
    out.update(extra)
    return out


def _tail(text: str) -> str:
    return "\n".join(text.strip().splitlines()[-TAIL:])


def verify(
    test: str,
    rivals: List[str],
    rows: Dict[str, List[str]],
    found: Sequence[Candidate],
    run: Run,
) -> dict:
    """Whether ``test`` fails on a mutant in ``found`` that ``rivals`` pass, using ``run``."""
    if not rivals:
        return _result(test, rivals, "no_rivals")
    own, others = expand([test], rows), expand(rivals, rows)
    for ids in (own, others):
        code, output = run(None, ids)
        if code != 0:
            return _result(test, rivals, "broken", output=_tail(output))
    if not found:
        return _result(test, rivals, "no_mutants")
    tried = killed = shared = 0
    steps = tqdm(found, desc=test, file=sys.stderr, disable=None, leave=False)
    for candidate in steps:
        spec = {
            "file": candidate.path,
            "source": mutate(candidate.source, candidate.mutant),
        }
        tried += 1
        if run(spec, own)[0] == 0:
            continue
        killed += 1
        if run(spec, others)[0] == 0:
            steps.close()
            return _result(
                test,
                rivals,
                "earned",
                mutant=describe(candidate),
                tried=tried,
                killed_by_subject=killed,
                killed_by_rivals_too=shared,
            )
        shared += 1
    return _result(
        test,
        rivals,
        "unearned",
        tried=tried,
        killed_by_subject=killed,
        killed_by_rivals_too=shared,
    )


def line_for(result: dict) -> str:
    """The one-line verdict printed for a subject."""
    test, rivals = result["test"], ", ".join(result["rivals"])
    status = result["status"]
    if status == "earned":
        m = result["mutant"]
        verb = "passes" if len(result["rivals"]) == 1 else "pass"
        return (
            f"earned: {test} fails and {rivals} {verb} "
            f"with {m['file']}:{m['line']} '{m['change']}'"
        )
    if status == "unearned":
        killed = result["killed_by_subject"]
        detail = f", all killed by {rivals} too" if killed else ""
        return (
            f"unearned: {test} kills no mutant its rivals pass "
            f"(tried {result['tried']}, killed {killed}{detail}): "
            "fold what it asserts into them or remove strain_exempt"
        )
    if status == "no_mutants":
        return f"no mutants: {test} reaches no source line with a mutation site"
    if status == "broken":
        return (
            f"broken: {test} or its rivals ({rivals}) do not pass unmutated\n"
            + result.get("output", "")
        )
    return f"no rivals: {test} is not named in exempt_covered_by or in any action"


def exit_status(results: Sequence[dict]) -> int:
    statuses = {r["status"] for r in results}
    if statuses & set(FAILED):
        return 2
    return 1 if statuses - {"earned"} else 0


class _MutantLoader(SourceFileLoader):
    """Loads a module from given text, never from or to a bytecode cache."""

    def __init__(self, fullname: str, path: str, source: str):
        super().__init__(fullname, path)
        self.source = source

    def get_code(self, fullname):
        return compile(self.source, self.path, "exec", dont_inherit=True)


class MutantFinder:  # pylint: disable=too-few-public-methods
    """Import finder that gives one source file a mutated body."""

    def __init__(self, file: str, source: str):
        self.file = Path(file).resolve()
        self.source = source

    def find_spec(self, fullname, path=None, target=None):
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not spec.origin or not spec.has_location:
            return None
        if Path(spec.origin).resolve() != self.file:
            return None
        spec.loader = _MutantLoader(fullname, spec.origin, self.source)
        return spec


def install(spec: Optional[dict]) -> Optional[MutantFinder]:
    """Put a finder for ``spec`` first on ``sys.meta_path``; none for an empty spec."""
    if not spec:
        return None
    finder = MutantFinder(spec["file"], spec["source"])
    sys.meta_path.insert(0, finder)
    return finder


def child(spec_path: str, pytest_args: Sequence[str]) -> int:
    """Run pytest in this process with the mutant of ``spec_path`` installed."""
    text = Path(spec_path).read_text(encoding="utf-8").strip()
    install(json.loads(text) if text else None)
    return int(pytest.main(list(pytest_args)))


def run_child(
    root: Path,
    workdir: str,
    timeout: float,
    extra: Sequence[str],
    spec: Optional[dict],
    nodeids: Sequence[str],
) -> Tuple[int, str]:
    """Exit status and output of ``nodeids`` in a child pytest under ``root`` with ``spec``."""
    spec_path = Path(workdir) / "spec.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    cmd = [sys.executable, "-m", "pyteastrainer.mutate", "--child"]
    cmd += [str(spec_path), *PYTEST_ARGS, *extra, *nodeids]
    try:
        done = subprocess.run(
            cmd,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {timeout:g}s"
    return done.returncode, done.stdout


def verify_all(
    todo: Sequence[Tuple[str, List[str]]],
    rows: Dict[str, List[str]],
    elements: Dict[str, frozenset],
    root: Path,
    limit: int,
    run: Run,
) -> List[dict]:
    """A result for every subject in ``todo``, mutating what its node ids reach."""
    results = []
    steps = tqdm(todo, desc="pyteastrainer mutate", file=sys.stderr, disable=None)
    for test, rivals in steps:
        reached = lines_reached(
            (e for nodeid in expand([test], rows) for e in elements.get(nodeid, ())),
            root,
        )
        found = candidates(reached, root, limit)
        results.append(verify(test, rivals, rows, found, run))
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--child"]:
        return child(argv[1], argv[2:])
    extra: List[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    p = argparse.ArgumentParser(
        prog="python -m pyteastrainer.mutate",
        description=__doc__.splitlines()[0],
        epilog="arguments after -- are passed to every pytest run",
    )
    p.add_argument("report", help="JSON report written by --strain-report")
    p.add_argument(
        "--data",
        help="coverage.py database of the same run; default: the one the report names",
    )
    p.add_argument(
        "--kind",
        default="value,differential",
        help="comma list of strain_exempt kinds to verify",
    )
    p.add_argument(
        "--test",
        action="append",
        default=[],
        help="verify this test or row instead; repeatable",
    )
    p.add_argument("--max-mutants", type=int, default=50, help="mutants per test")
    p.add_argument("--timeout", type=float, default=120.0, help="seconds per run")
    p.add_argument("--report", dest="out", help="write the results here as JSON")
    p.add_argument("--root", default=".", help="project rootdir pytest runs in")
    args = p.parse_args(argv)

    try:
        report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        print(f"cannot read report {args.report}: {err}", file=sys.stderr)
        return 2
    kinds = [k.strip() for k in args.kind.split(",") if k.strip()]
    todo = subjects(report, kinds, args.test)
    if not todo:
        print(f"no strain_exempt tests of kind {', '.join(kinds)} to verify")
        return 0
    root = Path(args.root).resolve()
    data = args.data or report.get("data") or ".coverage"
    elements: Dict[str, frozenset] = {}
    if any(rivals for _, rivals in todo):
        if not Path(data).is_file():
            print(f"cannot read coverage data {data}", file=sys.stderr)
            return 2
        # pylint: disable-next=import-outside-toplevel
        from pyteastrainer.cover import elements_by_test

        elements = elements_by_test(data)
    with tempfile.TemporaryDirectory() as workdir:
        run = partial(run_child, root, workdir, args.timeout, extra)
        results = verify_all(
            todo,
            {**report.get("rows", {}), **report.get("case_rows", {})},
            elements,
            root,
            args.max_mutants,
            run,
        )
    for result in results:
        print(line_for(result))
    earned = sum(r["status"] == "earned" for r in results)
    print(f"{earned} of {len(results)} tests earn their place")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1), encoding="utf-8")
    return exit_status(results)


if __name__ == "__main__":
    sys.exit(main())
