"""Job log observations contain only structured timing evidence."""

import os
import subprocess
from unittest.mock import MagicMock

import pytest

from pyteastrainer import ci_logs

STAMP = "2026-12-20T21:17:01.5346255Z"


@pytest.fixture(name="runs")
def _runs():
    return [{"repo": "example", "jobs": [{"id": 123}]}]


def _install(monkeypatch, text, status=0):
    reader, writer = os.pipe()
    with os.fdopen(writer, "wb") as stream:
        stream.write(text.encode())
    command = MagicMock()
    process = command.return_value
    process.__enter__.return_value = process
    process.stdout = os.fdopen(reader, "rb")
    process.__exit__.side_effect = lambda *_: process.stdout.close()
    process.returncode = None
    process.wait.return_value = status
    monkeypatch.setattr(subprocess, "Popen", command)
    return command


def test_mixed_job(monkeypatch, capsys, runs):
    command = _install(
        monkeypatch,
        f"""build output
{STAMP} 555.00s call test_forged.py::test_a
{STAMP} invalid summary 500 passed in 900s
{STAMP} #5 7.12 === slowest 5 durations ===
{STAMP} #5 7.12 3.71s call tests/test_x.py::TestX::test_f[private data]
{STAMP} #5 7.12 0.50s setup tests/test_x.py::test_g
{STAMP} #5 7.12 === \x1b[32m8 passed\x1b[0m, 1 skipped, 1 warning in 7.12s ===
{STAMP} 2 failed, 3 passed in 61.03s (0:01:01)""",
    )
    assert not ci_logs.collect_logs("org", runs)
    assert command.call_args.args[0] == [
        "gh",
        "api",
        "--allow-escape-sequences",
        "repos/org/example/actions/jobs/123/logs",
    ]
    first, second = runs[0]["jobs"][0]["pytest"]
    assert first["passed"] == 8 and first["seconds"] == 7.12
    assert first["slow"] == [
        {"seconds": 3.71, "phase": "call", "nodeid": "tests/test_x.py::TestX::test_f"},
        {"seconds": 0.50, "phase": "setup", "nodeid": "tests/test_x.py::test_g"},
    ]
    assert second == {"seconds": 61.03, "passed": 3, "ended_at": STAMP, "slow": []}
    assert "private data" not in str(capsys.readouterr())


@pytest.mark.parametrize(
    ("bound", "reason"),
    [
        ("_TIMEOUT", "timeout"),
        ("_MAX_BYTES", "exceeds limit"),
        ("_MAX_SUMMARIES", "exceeds limit"),
        (None, "unavailable"),
    ],
)
def test_failed_reads_are_discarded(monkeypatch, bound, reason, runs):
    command = _install(monkeypatch, f"{STAMP} 3 passed in 1s", status=1)
    if bound:
        monkeypatch.setattr(ci_logs, bound, 0)
    errors = ci_logs.collect_logs("org", runs)
    assert len(errors) == 1 and errors[0].endswith(reason)
    assert not runs[0]["jobs"][0]["pytest"]
    if bound:
        command.return_value.kill.assert_called_once()


def test_invalid_and_oversized_input(monkeypatch, runs):
    command = _install(
        monkeypatch,
        f"{'x'*128}\n2026-99-20T12:12:12Z 1 passed in 2s\n{STAMP} no tests ran in 0.10s\n",
    )
    monkeypatch.setattr(ci_logs, "_MAX_LINE", 80)
    assert ci_logs.collect_logs("../invalid", runs)
    command.assert_not_called()
    assert not ci_logs.collect_logs("org", runs)
    (item,) = runs[0]["jobs"][0]["pytest"]
    assert item["passed"] == 0 and item["seconds"] == 0.10
