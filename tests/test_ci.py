"""CI wall-time accounting and diagnostics."""

import json
import pytest
from pyteastrainer import ci


def _at(seconds):
    return f"2026-01-01T00:00:{seconds:02d}Z"


def _job(number, label, start, end):
    period = {
        "started_at": _at(start),
        "completed_at": _at(end),
        "conclusion": "success",
    }
    return {
        "id": number,
        "name": f"job {number}",
        "steps": [{"name": label, **period}],
        **period,
    }


def _run(number, *jobs, repo="core"):
    return {
        "repo": repo,
        "id": number,
        "event": "push",
        "path": "ci.yml",
        "run_started_at": _at(0),
        "updated_at": _at(59),
        "jobs": jobs,
    }


def test_parallel_matrix_and_log_evidence():
    job = _job(1, "Build and test", 0, 40)
    job["pytest"] = [
        {
            "ended_at": _at(41),
            "seconds": 21,
            "slow": [{"phase": "setup", "seconds": 10, "nodeid": "x::test_a"}],
        }
    ]
    other = _job(2, "Run pytest", 5, 30)
    other["steps"].append({"conclusion": "skipped"})
    run = _run(
        1,
        job,
        other,
        {"completed_at": None},
        _job(3, "Run docker/build-push-action", 0, 39),
    )
    result = ci.measure("org", run, {})
    assert (result["test"], result["mixed"], result["pytest"], result["build"]) == (
        35,
        40,
        20,
        39,
    )
    assert "Split" in ci.advice(result)
    job["steps"][0]["name"] = "Test"
    assert "fixture reuse in x::test_a" in ci.advice(ci.measure("org", run, {}))
    assert ci.duration([(3, 5), (2, 6), (8, 10), (1, 3)]) == 7


def test_rankings_and_job_triage():
    labels = {
        "Run docker build -t test .": "build",
        "Run docker build . && pytest": "mixed",
        "Run pip install pytest": "setup",
        "Run actions/checkout@v4": "setup",
        "Post Run pytest": "other",
        "Run test -f artifact": "other",
        "Lint and test": "mixed",
        "Compile": "build",
        "Restore cache": "setup",
        "Run make test": "test",
    }
    assert {name: ci.classify("core", name, {}) for name in labels} == labels
    runs = [_run(i, _job(i, "pytest", 0, i)) for i in (1, 20, 50)]
    runs.extend(
        [
            _run(4, _job(1, "Tests", 0, 19), repo="second"),
            _run(5, _job(1, "Compile", 0, 58), repo="third"),
            dict(_run(6, _job(1, "pytest", 0, 10)), event="pull_request"),
        ]
    )
    report = ci.analyze("org", {"repositories": 3, "errors": [], "runs": runs}, {})
    ranked = ci.ranking(report, "test", 5)
    assert len(ranked) == 2
    first, second = ranked[0], ranked[1]
    assert first["test"] == 20 and first["example"].endswith("/20")
    assert second["repo"] == "second"
    assert "durations" in first["suggestion"] and "phases" in second["suggestion"]
    assert "cache hits" in ci.render(report, 5)
    assert "No timed" in ci.advice({"jobs": []})
    for name, hint in [("Set up Python", "dependency"), ("Run bash", "map them")]:
        assert hint in ci.advice(ci.measure("org", _run(2, _job(1, name, 0, 30)), {}))
    assert "finished after" in ci.advice(
        ci.measure("org", _run(1, _job(1, "test", 0, 20), _job(2, "upload", 0, 30)), {})
    )


def test_cli_partial_report(monkeypatch, tmp_path, capsys):
    path = tmp_path / "audit.json"

    def collect(owner, since, count):
        assert (owner, since, count) == ("org", "2026-01-01", 2)
        return {
            "repositories": 1,
            "errors": [],
            "runs": [_run(7, _job(1, "Run oracle", 0, 40), _job(2, "Run lint", 0, 15))],
        }

    def logs(owner, chosen):
        job = chosen[0]["jobs"][0]
        assert owner == "org" and len(chosen) == 1 and job["id"] == 1
        job["pytest"] = [{"ended_at": _at(39), "seconds": 30, "slow": []}]
        return ["partial"]

    monkeypatch.setattr(ci.github, "collect", collect)
    monkeypatch.setattr(ci.ci_logs, "collect_logs", logs)
    assert (
        ci.main(
            [
                "org",
                "--since",
                "2026-01-01",
                "--samples",
                "2",
                "--logs",
                "1",
                "--test-step",
                "core:*oracle",
                "--report",
                str(path),
            ]
        )
        == 2
    )
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["workflows"][0]["test"] == 40
    assert report["rankings"]["test"] == ["https://github.com/org/core/actions/runs/7"]
    output = capsys.readouterr().out
    assert "Warning: partial" in output and "0.50 min" in output
    with pytest.raises(SystemExit):
        ci.main(["../invalid"])
